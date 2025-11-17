#include <iostream>
#include <sfr/general.h>
#include <sfr/slanted.h>
#include <sfr/cylinder.h>
#include <opencv2/core/utils/logger.hpp>
#include <numeric>
#include <fstream>


void test_slanted(){
    std::string path =  R"(D:\Code\cpp\Implements\sfrmat5_dist\Example_Images\Test_edge1_mono.tif)";
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);

    img = sfr::auto_rotate_vertical(img);

    // 1. 多项式边缘拟合（例如 5 次，和 sfrmat5 默认一致）
    std::vector<double> loc;
    int npol = 5;
    auto fitme = sfr::poly_edge_fit(img, npol, &loc);


    // 4. 在图像上绘制拟合的边缘线
// loc[i] 代表第 i 行的边缘列坐标（可能是浮点），用一个彩色图叠加显示
    cv::Mat colorImg;
    cv::cvtColor(img, colorImg, cv::COLOR_GRAY2BGR);

    for (int y = 0; y < static_cast<int>(loc.size()); ++y) {
        double x = loc[y];
        int xi = static_cast<int>(std::round(x));
        if (xi >= 0 && xi < colorImg.cols) {
            // 你可以画点，也可以画一条小横线，下面画单像素点
            colorImg.at<cv::Vec3b>(y, xi) = cv::Vec3b(0, 0, 255); // 红色
        }
    }

    // 也可以用 poly 系数重新采样画线（效果更平滑），例如：

    for (int y = 0; y < img.rows; ++y) {
        double x = sfr::polyval(std::vector<double>{static_cast<double>(y)}, fitme)[0];
        int xi = static_cast<int>(std::round(x));
        if (xi >= 0 && xi < colorImg.cols) {
            colorImg.at<cv::Vec3b>(y, xi) = cv::Vec3b(0, 255, 0); // 绿色
        }
    }

    // 2. 用多项式拟合结果投影 ESF
    int nbin = sfr::factor; // 4
    auto esf = sfr::esf(img, fitme, nbin);

    // 3. LSF / MTF / MTF10 与之前相同
    auto lsf = sfr::lsf(esf);
    auto mtf = sfr::mtf(lsf);
    double mtf10 = sfr::mtf10(mtf);
    double mtf50 = sfr::mtf50(mtf);

    int nn = static_cast<int>(esf.size());   // ESF 长度，对应 MATLAB 的 nn
    double del = 1.0;                        // 像素间距，如果 MATLAB 用的是 1 像素就写 1
    double del2 = del / nbin;               // 与 MATLAB 中的 del2 对齐

    std::ofstream ofs("sfr_result.csv");
    if (!ofs) {
        std::cerr << "Failed to open sfr_result.csv for writing\n";
    }
    else {
        ofs << "Freq(cy/pixel),SFR\n";   // 横轴现在是物理频率
        const int N = static_cast<int>(mtf.size());
        for (int i = 0; i < N; ++i) {
            // 对应 MATLAB: freq(i+1) = (i)/(del2*nn)
            double f = static_cast<double>(i) / (del2 * nn);
            ofs << f << "," << mtf[i] << "\n";
        }
        ofs.close();
        std::cout << "SFR table written to sfr_result.csv\n";
    }


    std::cout << "Index\tFreq(cy/pixel)\tMTF\n";
    const int N = static_cast<int>(mtf.size());
    for (int i = 0; i < N; ++i) {
        double f = static_cast<double>(i) / (del2 * nn);
        std::cout << i << '\t' << f << '\t' << mtf[i] << '\n';
    }
    std::cout << "=============================\n";
    std::cout << "MTF10 (norm freq, poly edge): " << mtf10 << '\n';
}

void test_cylinder(){
    std::string path = R"(D:\Code\python\mtf_final\data\000-4.tif)"; // 直径4mm
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    std::cout << img.size() << '\n';
    auto circle = sfr::circle_fit(img, 100);
    auto [cx, cy, r] = circle;
    std::cout << "cx:" << cx << " cy:" << cy <<  " r:" << r << '\n';
    const float roi = 8, binsize = 1. / 32;
    auto esf = sfr::esf(img, {cx, cy, r}, roi, binsize);
    std::cout << std::max_element(esf.begin(), esf.end(), [](auto lop, auto rop) { return lop.y < rop.y;})->x << '\n';
    // for (auto& val : esf) std::cout << val.x << ',' << val.y << '\n';
    std::cout << "===========lsf================" << '\n';
    auto lsf = sfr::lsf(esf);
    for (auto& val : lsf) std::cout << val.x << ',' << val.y << '\n';
    std::cout << "===========mtf================" << '\n';
    auto mtf = sfr::mtf(lsf, binsize * 0.5 * 4 / r * 25);
    for (auto& val : mtf) std::cout << val.x << ',' << val.y << '\n';
    std::cout << "mtf10:" << sfr::mtf10(mtf) << '\n';
}

int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    test_slanted();
    // test_cylinder();

}