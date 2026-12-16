#include "sensor_msgs/msg/camera_info.hpp"
#include <mutex>

struct StereoRectifier {
    std::mutex mtx;
    bool hasLeft = false;
    bool hasRight = false;
    bool mapsReady = false;

    cv::Mat map1_left, map2_left;
    cv::Mat map1_right, map2_right;

    void updateFromMsg(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mtx);
        if (mapsReady) return; // Already initialized

        // Extract K (3x3), D (1xN), R (3x3), and top-left 3x3 of P (3x4)
        cv::Mat K = cv::Mat(3, 3, CV_64F, const_cast<double*>(msg->k.data())).clone();
        cv::Mat D = cv::Mat(1, static_cast<int>(msg->d.size()), CV_64F, const_cast<double*>(msg->d.data())).clone();
        cv::Mat R = cv::Mat(3, 3, CV_64F, const_cast<double*>(msg->r.data())).clone();
        cv::Mat P_full = cv::Mat(3, 4, CV_64F, const_cast<double*>(msg->p.data()));
        cv::Mat P_3x3 = P_full(cv::Rect(0, 0, 3, 3)).clone();

        cv::Size imgSize(msg->width, msg->height);

        if (msg->header.frame_id == "left_camera_optical_frame" && !hasLeft) {
            cv::initUndistortRectifyMap(K, D, R, P_3x3, imgSize, CV_16SC2, map1_left, map2_left);
            hasLeft = true;
            std::cout << "[INFO] Left camera calibration loaded from /autocamera/cam_info" << std::endl;
        } 
        else if (msg->header.frame_id == "right_camera_optical_frame" && !hasRight) {
            cv::initUndistortRectifyMap(K, D, R, P_3x3, imgSize, CV_16SC2, map1_right, map2_right);
            hasRight = true;
            std::cout << "[INFO] Right camera calibration loaded from /autocamera/cam_info" << std::endl;
        }

        if (hasLeft && hasRight) {
            mapsReady = true;
            std::cout << "[SUCCESS] Stereo rectification maps ready!" << std::endl;
        }
    }
};