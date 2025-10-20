#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <chrono>
#include <algorithm>

#include <opencv2/opencv.hpp>

// ONNX Runtime include path for v1.8.0
#include "onnxruntime-1.8.0/include/onnxruntime_cxx_api.h"

// === CONFIG ===
const int CHAR_W = 28, CHAR_H = 28;
const int CAM_W = 400, CAM_H = 300;
const int MIN_FRAMES_TO_CONFIRM = 5;
const int MAX_DISTANCE = 10;
const int MAX_MISSED_FRAMES = 7;

struct TrackedBox {
    int x, y, w, h;
    int frame_count = 1;
    int missed_frames = 0;
    cv::Point center;
    TrackedBox(int _x, int _y, int _w, int _h)
        : x(_x), y(_y), w(_w), h(_h), center(_x + _w / 2, _y + _h / 2) {
    }
    void update(int _x, int _y, int _w, int _h) {
        x = _x; y = _y; w = _w; h = _h;
        center = cv::Point(x + w / 2, y + h / 2);
        frame_count++; missed_frames = 0;
    }
    double distance_to_rect(int px, int py, int pw, int ph) const {
        double cx = px + pw / 2.0;
        double cy = py + ph / 2.0;
        return std::hypot(cx - center.x, cy - center.y);
    }
};

// Compute solidity = contourArea / boundingRectArea

static double contour_solidity(const std::vector<cv::Point>& contour) { 
double area = std::max(1.0, cv::contourArea(contour)); 
cv::Rect r = cv::boundingRect(contour); double rect_area = std::max(1.0, double(r.width) * double(r.height)); 
return area / rect_area; 
}
// ---------- resize giữ tỉ lệ + padding ----------
static cv::Mat resize_with_padding(const cv::Mat &img, cv::Size size = cv::Size(CHAR_W, CHAR_H), int pad_value = 0) {
    int target_w = size.width;
    int target_h = size.height;
    int h = img.rows, w = img.cols;

    if (h == 0 || w == 0) {
        return cv::Mat(size, img.type(), cv::Scalar(pad_value));
    }

    double scale = std::min((double)target_w / w, (double)target_h / h);
    int new_w = std::max(1, (int)(w * scale));
    int new_h = std::max(1, (int)(h * scale));

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_AREA);

    cv::Mat canvas(size, resized.type(), cv::Scalar(pad_value));
    int x_off = (target_w - new_w) / 2;
    int y_off = (target_h - new_h) / 2;
    resized.copyTo(canvas(cv::Rect(x_off, y_off, new_w, new_h)));
    return canvas;
}
int main() {
    const std::string model_path = "character_recognition_model_opset11.onnx";
    const std::string class_idx_path = "class_indices.txt";
    // load labels (sanitized)
    std::map<int, std::string> class_indices;
    {
        std::ifstream f(class_idx_path.c_str(), std::ios::binary);
        if (!f) { std::cerr << "Cannot open " << class_idx_path << "\n"; return -1; }
        auto trim_and_strip = [](std::string s) {
            // remove UTF-8 BOM if present
            if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) {
                s.erase(0, 3);
            }
            // remove CR/LF
            s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
            s.erase(std::remove(s.begin(), s.end(), '\n'), s.end());
            // trim spaces both ends
            while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
            while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
            return s;
        };
        std::string line;
        while (std::getline(f, line)) {
            std::size_t p = line.find(':');
            if (p != std::string::npos) {
                int idx = std::atoi(line.substr(0, p).c_str());
                std::string lbl = line.substr(p + 1);
                lbl = trim_and_strip(lbl);
                // keep only printable ASCII for putText
                lbl.erase(std::remove_if(lbl.begin(), lbl.end(),
                    [](unsigned char c){ return c < 32 || c > 126; }),
                    lbl.end());
                if (lbl.empty()) lbl = "?";
                class_indices[idx] = lbl;
            }
        }
    }

    // ONNX Runtime init
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "char_rec");
    Ort::SessionOptions sess_opts;
    sess_opts.SetIntraOpNumThreads(1);
    sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

#ifdef _WIN32
    std::wstring wmodel = utf8_to_wstring(model_path);
    Ort::Session session(env, wmodel.c_str(), sess_opts);
#else
    Ort::Session session(env, model_path.c_str(), sess_opts);
#endif

    Ort::AllocatorWithDefaultOptions allocator;

    // Get input/output names
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    size_t in_count = session.GetInputCount();
    size_t out_count = session.GetOutputCount();
    for (size_t i = 0; i < in_count; ++i) {
        char* name = session.GetInputName(i, allocator);
        input_names.push_back(name);
        allocator.Free(name);
    }
    for (size_t i = 0; i < out_count; ++i) {
        char* name = session.GetOutputName(i, allocator);
        output_names.push_back(name);
        allocator.Free(name);
    }

    // Camera init
    cv::VideoCapture cap(0);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, CAM_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_H);
    if (!cap.isOpened()) { std::cerr << "Cannot open camera\n"; return -1; }
    std::vector<TrackedBox> tracked_boxes;
    int frame_id = 0;
    auto prev_time = std::chrono::high_resolution_clock::now();

    // create CLAHE for contrast enhancement
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        frame_id++;

      // preprocessing
        cv::Mat resized; cv::resize(frame, resized, cv::Size(CAM_W, CAM_H));
        // bilateral filter
        cv::Mat denoised; cv::bilateralFilter(resized, denoised, 9, 75, 75);
        // grayscale
        cv::Mat gray; cv::cvtColor(denoised, gray, cv::COLOR_BGR2GRAY);
        // equalize / CLAHE to mitigate illumination
        cv::Mat equalized;
        clahe->apply(gray, equalized);
        // adaptive threshold (Gaussian) on equalized image
        cv::Mat adaptive; cv::adaptiveThreshold(equalized, adaptive, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
            cv::THRESH_BINARY_INV, 19, 9);
        cv::Mat edges; cv::Canny(adaptive, edges, 80, 180);
        // detect contours
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        std::vector<cv::Rect> detected_boxes;
        detected_boxes.reserve(contours.size());

        for (size_t i = 0; i < contours.size(); ++i) {
            // filter tiny contours early
            double area = cv::contourArea(contours[i]);
            if (area < 120.0) continue;
            // approximate polygon -> keep near-rectangles
            std::vector<cv::Point> approx;
            double peri = cv::arcLength(contours[i], true);
            cv::approxPolyDP(contours[i], approx, 0.02 * peri, true);
            // require contour to be reasonably rectangular (4 vertices) OR at least convex
            bool is_rect_like = (approx.size() == 4 && cv::isContourConvex(approx));
            // compute bounding rect and aspect ratio
            cv::Rect r = cv::boundingRect(contours[i]);
            double ar = (double)r.height / std::max(1.0, (double)r.width);
            // solidity (area/rect_area) to avoid very sparse contours
            double solidity = contour_solidity(contours[i]);
            // size and shape filters (tuned to expected character-like boxes)
            bool size_ok = (r.width >= 20 && r.width <= 100 && r.height >= 40 && r.height <= 200 && area > 150.0);
            bool shape_ok = (ar > 1.0 && ar < 5.0);

            if ((is_rect_like || (solidity > 0.35 && shape_ok)) && size_ok) {
                detected_boxes.push_back(r);
            }
        }

        std::vector<cv::Rect> final_boxes;
        for (auto &r : detected_boxes) {
            // crop edges mask to compute solidity on merged area
            cv::Rect rr = r & cv::Rect(0,0,edges.cols, edges.rows);
            if (rr.width <= 0 || rr.height <= 0) continue;
            cv::Mat mask = edges(rr);
            double nonzero = cv::countNonZero(mask);
            double rect_area = double(rr.width) * double(rr.height);
            double ratio = nonzero / std::max(1.0, rect_area);
            // require at least some edge density
            if (ratio > 0.004) {
                final_boxes.push_back(rr);
            }
        }
        // ---------------- tracking update----------------
        for (size_t i = 0; i < tracked_boxes.size(); ++i) tracked_boxes[i].missed_frames++;
        for (size_t i = 0; i < final_boxes.size(); ++i) {
            bool matched = false;
            for (size_t j = 0; j < tracked_boxes.size(); ++j) {
                if (tracked_boxes[j].distance_to_rect(final_boxes[i].x, final_boxes[i].y, final_boxes[i].width, final_boxes[i].height) < MAX_DISTANCE) {
                    tracked_boxes[j].update(final_boxes[i].x, final_boxes[i].y, final_boxes[i].width, final_boxes[i].height);
                    matched = true; break;
                }
            }
            if (!matched) tracked_boxes.push_back(TrackedBox(final_boxes[i].x, final_boxes[i].y, final_boxes[i].width, final_boxes[i].height));
        }
        tracked_boxes.erase(std::remove_if(tracked_boxes.begin(), tracked_boxes.end(),
            [](const TrackedBox& tb) { return tb.missed_frames > MAX_MISSED_FRAMES; }), tracked_boxes.end());

        // prepare stable boxes for ONNX 
        std::vector<TrackedBox*> stable_refs;
        std::vector<float> input_tensor;
        for (size_t i = 0; i < tracked_boxes.size(); ++i) {
            TrackedBox &tb = tracked_boxes[i];
            if (tb.frame_count >= MIN_FRAMES_TO_CONFIRM) {
                cv::Rect roi(tb.x, tb.y, tb.w, tb.h);
                roi &= cv::Rect(0, 0, adaptive.cols, adaptive.rows);
                if (roi.width <= 0 || roi.height <= 0) continue;
                cv::Mat crop = adaptive(roi).clone();
                crop = resize_with_padding(crop, cv::Size(CHAR_W, CHAR_H), 0);
                crop.convertTo(crop, CV_32F, 1.0f / 255.0f);
                for (int r = 0; r < CHAR_H; ++r)
                    for (int c = 0; c < CHAR_W; ++c)
                        input_tensor.push_back(crop.at<float>(r, c));
                stable_refs.push_back(&tb);
            }
        }

        cv::Mat annotated = resized.clone();
        if (!stable_refs.empty()) {
            size_t N = stable_refs.size();
            std::vector<int64_t> input_shape;
            input_shape.push_back((int64_t)N);
            input_shape.push_back(CHAR_H);
            input_shape.push_back(CHAR_W);
            input_shape.push_back(1);

            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
            Ort::Value input_tensor_value = Ort::Value::CreateTensor<float>(mem_info,
                input_tensor.data(),
                input_tensor.size(),
                input_shape.data(),
                input_shape.size());

            std::vector<const char*> in_cstr, out_cstr;
            for (size_t i = 0; i < input_names.size(); ++i) in_cstr.push_back(input_names[i].c_str());
            for (size_t i = 0; i < output_names.size(); ++i) out_cstr.push_back(output_names[i].c_str());

            auto output_tensors = session.Run(Ort::RunOptions{ nullptr },
                in_cstr.data(), &input_tensor_value, 1,
                out_cstr.data(), 1);

            Ort::Value& out0 = output_tensors.front();
            float* out_data = out0.GetTensorMutableData<float>();
            std::vector<int64_t> out_shape = out0.GetTensorTypeAndShapeInfo().GetShape();
            int64_t num_classes = (out_shape.size() >= 2) ? out_shape[1] : 1;

            for (size_t i = 0; i < N; ++i) {
                float* row = out_data + i * num_classes;
                int best = int(std::max_element(row, row + num_classes) - row);
                std::string label = class_indices[best];

                // sanitize: remove non-printable ASCII
                label.erase(std::remove_if(label.begin(), label.end(),
                    [](unsigned char c){ return c < 32 || c > 126; }),
                    label.end());
                TrackedBox* tb = stable_refs[i];
                cv::rectangle(annotated, cv::Rect(tb->x, tb->y, tb->w, tb->h), cv::Scalar(0, 0, 255), 2);
                cv::putText(annotated, label, cv::Point(tb->x, tb->y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);
            }
        }

        auto now = std::chrono::high_resolution_clock::now();
        double fps = 1.0 / std::chrono::duration<double>(now - prev_time).count();
        prev_time = now;
        cv::putText(annotated, "FPS: " + std::to_string(fps).substr(0, 5),
            cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
        cv::imshow("Live Character Recognition", annotated);
        if ((cv::waitKey(1) & 0xFF) == 'q') break;
    }

    return 0;
}

