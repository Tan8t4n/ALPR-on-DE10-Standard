#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <chrono>  // for FPS timing

// Configuration
const int CAM_W = 400;
const int CAM_H = 300;
const int MIN_FRAMES_TO_CONFIRM = 5;
const int MAX_DISTANCE = 20; // allow larger matching distance for camera jitter
const int MAX_MISSED_FRAMES = 5;
const double SMOOTHING_FACTOR = 0.3;

struct TrackedBox {
    int x, y, w, h;
    int frame_count = 1;
    int missed_frames = 0;
    cv::Point center;

    TrackedBox(int _x, int _y, int _w, int _h)
        : x(_x), y(_y), w(_w), h(_h), center(_x + _w / 2, _y + _h / 2) {}

    void update(int _x, int _y, int _w, int _h) {
        // smoothing update to reduce jitter
        x = static_cast<int>(x * (1.0 - SMOOTHING_FACTOR) + _x * SMOOTHING_FACTOR);
        y = static_cast<int>(y * (1.0 - SMOOTHING_FACTOR) + _y * SMOOTHING_FACTOR);
        w = static_cast<int>(w * (1.0 - SMOOTHING_FACTOR) + _w * SMOOTHING_FACTOR);
        h = static_cast<int>(h * (1.0 - SMOOTHING_FACTOR) + _h * SMOOTHING_FACTOR);
        center = cv::Point(x + w / 2, y + h / 2);
        frame_count++;
        missed_frames = 0;
    }

    double distance_to(int px, int py) const {
        double cx = px + w / 2.0;
        double cy = py + h / 2.0;
        return std::hypot(cx - center.x, cy - center.y);
    }
};

static double contour_solidity(const std::vector<cv::Point>& contour) {
    double area = std::max(1.0, cv::contourArea(contour));
    cv::Rect r = cv::boundingRect(contour);
    double rect_area = std::max(1.0, double(r.width) * double(r.height));
    return area / rect_area;
}

int main() {
#ifdef CV_CAP_V4L2
    cv::VideoCapture cap(0, cv::CAP_V4L2);
#else
    cv::VideoCapture cap(0);
#endif
    cap.set(cv::CAP_PROP_FRAME_WIDTH, CAM_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_H);
    if (!cap.isOpened()) { std::cerr << "Cannot open camera\n"; return -1; }

    std::vector<TrackedBox> tracked_boxes;
    auto prev_time = std::chrono::steady_clock::now();

    cv::Mat sharpen_kernel = (cv::Mat_<float>(3, 3) << 
        0, -1, 0,
       -1,  5,-1,
        0, -1, 0);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8,8));

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;

        // --- improved preprocessing ---
        cv::Mat resized; cv::resize(frame, resized, cv::Size(CAM_W, CAM_H));

        // denoise but preserve edges
        cv::Mat denoised; cv::bilateralFilter(resized, denoised, 9, 75, 75);

        // small gaussian + sharpen
        cv::Mat blurred; cv::GaussianBlur(denoised, blurred, cv::Size(5,5), 0);
        cv::Mat sharpened; cv::filter2D(blurred, sharpened, -1, sharpen_kernel);

        // grayscale + CLAHE
        cv::Mat gray; cv::cvtColor(sharpened, gray, cv::COLOR_BGR2GRAY);
        cv::Mat equalized; clahe->apply(gray, equalized);

        // small open to remove pepper noise
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
        cv::Mat opened; cv::morphologyEx(equalized, opened, cv::MORPH_OPEN, kernel, cv::Point(-1,-1), 1);

        // adaptive gaussian threshold
        cv::Mat adaptive; cv::adaptiveThreshold(opened, adaptive, 255,
            cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 19, 9);

        // close to join components
        cv::Mat morph; cv::morphologyEx(adaptive, morph, cv::MORPH_CLOSE, kernel, cv::Point(-1,-1), 2);

        // edge emphasizing
        cv::Mat gradient; cv::morphologyEx(opened, gradient, cv::MORPH_GRADIENT, kernel);
        cv::Mat edges; cv::Canny(gradient, edges, 80, 180);

        // find contours
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        std::vector<cv::Rect> detected_boxes;
        detected_boxes.reserve(contours.size());

        for (size_t i = 0; i < contours.size(); ++i) {
            double area = cv::contourArea(contours[i]);
            if (area < 120.0) continue;
            double peri = cv::arcLength(contours[i], true);
            std::vector<cv::Point> approx;
            cv::approxPolyDP(contours[i], approx, 0.02 * peri, true);
            bool rect_like = (approx.size() == 4 && cv::isContourConvex(approx));
            cv::Rect r = cv::boundingRect(contours[i]);
            double ar = double(r.height) / std::max(1.0, double(r.width));
            double solidity = contour_solidity(contours[i]);
            bool size_ok = (r.width >= 20 && r.width <= 100 && r.height >= 40 && r.height <= 200 && area > 150.0);
            bool shape_ok = (ar > 1.0 && ar < 5.0);
            if ((rect_like || (solidity > 0.35 && shape_ok)) && size_ok) detected_boxes.push_back(r);
        }

        // --- filter by edge density ---
        std::vector<cv::Rect> final_boxes;
        for (auto &r : detected_boxes) {
            cv::Rect rr = r & cv::Rect(0,0,edges.cols, edges.rows);
            if (rr.width <= 0 || rr.height <= 0) continue;
            cv::Mat mask = edges(rr);
            double nonzero = cv::countNonZero(mask);
            double rect_area = double(rr.width) * double(rr.height);
            double ratio = nonzero / std::max(1.0, rect_area);
            if (ratio > 0.004) final_boxes.push_back(rr);
        }

        // --- tracking update ---
        for (size_t i = 0; i < tracked_boxes.size(); ++i) tracked_boxes[i].missed_frames++;
        for (size_t i = 0; i < final_boxes.size(); ++i) {
            bool matched = false;
            for (size_t j = 0; j < tracked_boxes.size(); ++j) {
                if (tracked_boxes[j].distance_to(final_boxes[i].x, final_boxes[i].y) < MAX_DISTANCE) {
                    tracked_boxes[j].update(final_boxes[i].x, final_boxes[i].y,
                                            final_boxes[i].width, final_boxes[i].height);
                    matched = true; break;
                }
            }
            if (!matched)
                tracked_boxes.push_back(
                    TrackedBox(final_boxes[i].x, final_boxes[i].y,
                               final_boxes[i].width, final_boxes[i].height));
        }
        tracked_boxes.erase(
            std::remove_if(tracked_boxes.begin(), tracked_boxes.end(),
                [](const TrackedBox& tb){ return tb.missed_frames > MAX_MISSED_FRAMES; }),
            tracked_boxes.end());

        // --- draw results: only confirmed green boxes ---
        cv::Mat annotated = resized.clone();
        for (auto &tb : tracked_boxes) {
            if (tb.frame_count >= MIN_FRAMES_TO_CONFIRM) {
                cv::rectangle(annotated,
                              cv::Rect(tb.x, tb.y, tb.w, tb.h),
                              cv::Scalar(0,255,0), 2);
                std::string size_text = std::to_string(tb.w) + "x" + std::to_string(tb.h);
                cv::putText(annotated, size_text,
                            cv::Point(tb.x, tb.y - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5,
                            cv::Scalar(0,255,0), 1);
            }
        }

        // fps
        auto now = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = now - prev_time;
        double fps = (elapsed.count() > 0.0) ? (1.0 / elapsed.count()) : 0.0;
        prev_time = now;
        cv::putText(annotated, "FPS: " + std::to_string(fps).substr(0,5),
                    cv::Point(10,28), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    cv::Scalar(0,255,0), 2);

        cv::imshow("Bounding Boxes", annotated);


        int k = (cv::waitKey(1) & 0xFF);
        if (k == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
