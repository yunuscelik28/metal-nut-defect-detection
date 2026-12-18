#include "defect_detector.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

using namespace std;
using namespace cv;

// two groups of image paths: limits are measured on calibration and then
// checked on verification (images the limits have never seen)
struct DatasetSplit {
  vector<string> calibration;
  vector<string> verification;
};

// biggest value of each measurement seen on the calibration images
struct Maxima {
  double perimeter = 0.0;
  int ringPixels = 0;
  int colorPixels = 0;
};

/*
 * splitDataSet
 * - sorts the paths first, glob does not promise any order
 * - every 3rd image goes to verification (the one with remainder heldOut, 0, 1
 * or 2), the rest to calibration
 * - same folder = same split every time, so the result can be repeated
 * files is a copy on purpose, sort changes it and the caller's list stays safe
 */
DatasetSplit splitDataSet(vector<string> files, int heldOut) {
  DatasetSplit split;
  sort(files.begin(), files.end());

  for (int i = 0; i < static_cast<int>(files.size()); ++i) {
    if (i % 3 == heldOut) {
      split.verification.push_back(files[i]);
    } else {
      split.calibration.push_back(files[i]);
    }
  }

  return split;
}

/*
 * findMaxima
 * - measures every calibration image and keeps the biggest perimeter,
 *   ring pixels and color pixels
 * - broken images and images without a nut are skipped
 */
Maxima findMaxima(const vector<string> &calib) {
  Maxima maxima;

  for (int i = 0; i < static_cast<int>(calib.size()); ++i) {
    Mat img = imread(calib[i]);

    if (img.empty()) {
      continue;
    }

    Mat comparison;
    InspectionResult inspection = inspectNut(img, comparison);

    if (!inspection.processingOk) {
      continue;
    }

    if (inspection.perimeter > maxima.perimeter) {
      maxima.perimeter = inspection.perimeter;
    }
    if (inspection.ringPixels > maxima.ringPixels) {
      maxima.ringPixels = inspection.ringPixels;
    }
    if (inspection.colorPixels > maxima.colorPixels) {
      maxima.colorPixels = inspection.colorPixels;
    }
  }

  return maxima;
}

/*
 * countExceeding
 * - counts the images where at least one measurement is bigger than the
 *   calibration maximum (||, the same "any one is enough" rule as inspectNut)
 * - on good nuts every image counted here would be a false alarm
 */
int countExceeding(const vector<string> &files, const Maxima &calibMax) {
  int count = 0;

  for (int i = 0; i < static_cast<int>(files.size()); ++i) {
    Mat img = imread(files[i]);

    if (img.empty()) {
      continue;
    }

    Mat comparison;
    InspectionResult inspection = inspectNut(img, comparison);

    if (!inspection.processingOk) {
      continue;
    }

    if (inspection.perimeter > calibMax.perimeter ||
        inspection.colorPixels > calibMax.colorPixels ||
        inspection.ringPixels > calibMax.ringPixels) {
      ++count;
    }
  }

  return count;
}

/*
 * runValidation
 * - use it on a folder of good nuts (train/good)
 * - limits come from the calibration part only, then we count how many of the
 *   unseen verification images go over them (0 = the limits hold up)
 */
int runValidation(const string &folder) {
  vector<string> files;
  glob(folder + "/*.png", files, false);

  if (files.empty()) {
    cerr << "Error: folder is empty..." << "\n";
    return -1;
  }

  DatasetSplit split = splitDataSet(files, 0);
  Maxima maxima = findMaxima(split.calibration);
  int count = countExceeding(split.verification, maxima);

  cout << "Calibration: " << split.calibration.size() << " images,"
       << " max perimeter: " << maxima.perimeter << ", "
       << "max ring: " << maxima.ringPixels << ", "
       << "max color: " << maxima.colorPixels << "\n";
  cout << "Verification: " << split.verification.size() << ", " << count
       << " exceed these values" << "\n";

  return 0;
}

/*
 * runRotation
 * - use it on a folder of good nuts (train/good)
 * - repeats the split 3 times, every image is in verification exactly once
 * - prints how much bigger (+) or smaller (-) the biggest value of the
 *   verification part is than the one of the calibration part, in percent
 * - compare it with our safety margin: perimeter 1.7%, color 10%
 * - ring is skipped, its calibration maximum is 0 and we can't divide by 0
 */
int runRotation(const string &folder) {
  vector<string> files;
  glob(folder + "/*.png", files, false);

  if (files.empty()) {
    cerr << "Error: folder is empty..." << "\n";
    return -1;
  }

  for (int heldOut = 0; heldOut < 3; ++heldOut) {
    DatasetSplit split = splitDataSet(files, heldOut);
    Maxima calibMax = findMaxima(split.calibration);
    Maxima verifMax = findMaxima(split.verification);

    double perimeterDiff =
        100.0 * (verifMax.perimeter - calibMax.perimeter) / calibMax.perimeter;
    // 100.0 first: colorPixels are int, an int division would cut the decimals
    double colorDiff = 100.0 * (verifMax.colorPixels - calibMax.colorPixels) /
                       calibMax.colorPixels;

    cout << "Split: " << heldOut << " :perimeter " << perimeterDiff
         << "%, color " << colorDiff << "%" << "\n";
  }

  return 0;
}

/*
 * runFolder
 * - checks every .png in the folder
 * - writes one line per image to results.csv
 * - prints how many were DEFECT / OK at the end
 * - measures the time of inspectNut only (not imread), so we time the
 *   algorithm and not the disk, then prints the average per image
 * No windows here, otherwise 220 windows would open.
 */
int runFolder(const string &folder) {
  vector<string> files;
  glob(folder + "/*.png", files, false);

  if (files.empty()) {
    cerr << "Error: folder is empty..." << "\n";
    return -1;
  }

  ofstream csv("results.csv");

  if (!csv.is_open()) {
    cerr << "Error: results.csv couldn't open..." << "\n";
    return -1;
  }

  csv << "file,perimeter,ringPixels,colorPixels,result" << "\n";
  csv << fixed << setprecision(2);

  int defectCount = 0;
  int okCount = 0;

  TickMeter tm;

  for (int i = 0; i < static_cast<int>(files.size()); ++i) {
    string path = files[i];

    Mat image = imread(path);

    // continue, not return: one broken image shouldn't stop the whole folder
    if (image.empty()) {
      cerr << "Error: Image file not found at " << path << "\n";
      continue;
    }

    Mat comparison;
    tm.start();
    InspectionResult inspection = inspectNut(image, comparison);
    tm.stop();

    if (!inspection.processingOk) {
      cerr << "Error: nut not found" << "\n";
      csv << path << ",0,0,0,ERROR" << "\n";
      continue;
    }

    csv << path << "," << inspection.perimeter << "," << inspection.ringPixels
        << "," << inspection.colorPixels << ","
        << (inspection.isDefective ? "DEFECT" : "OK") << "\n";

    if (inspection.isDefective) {
      ++defectCount;
    } else {
      ++okCount;
    }
  }
  double avgMs = 0, totalMs = 0;
  totalMs = tm.getTimeMilli();
  if (tm.getCounter() != 0) {
    avgMs = totalMs / tm.getCounter();
  }
  csv.close();

  if (!csv) {
    cerr << "An error occurred while writing the CSV.\n";
    return -1;
  }

  cout << defectCount << " DEFECT / " << okCount << " OK  " << "\n";
  cout << "Time: " << avgMs << " ms per image " << "(" << totalMs / 1000.0
       << " s total.)" << "\n";
  cout << "The results have been written to the results.csv file..\n";

  return 0;
}

int main(int argc, char **argv) {
  // usage: ./mtest <image>              -> prints the result and shows the
  // image
  //        ./mtest <folder>             -> checks all images, writes
  //        results.csv
  //        ./mtest <folder> --validate  -> split check: do limits from 2/3 of
  //                                        the images hold on the other 1/3?
  //        ./mtest <folder> --rotate    -> same check 3 times, every image is
  //                                        in the verification part once
  if (argc < 2) {
    cerr << "Usage: ./mtest <image_or_folder> [--validate | --rotate]\n";
    return -1;
  }

  string path = argv[1];

  if (filesystem::is_directory(path)) {
    if (argc == 3 && string(argv[2]) == "--validate") {
      return runValidation(path);
    }
    if (argc == 3 && string(argv[2]) == "--rotate") {
      return runRotation(path);
    }
    return runFolder(path);
  }

  Mat image = imread(path);

  if (image.empty()) {
    cerr << "Error: Image file not found at " << path << "\n";
    return -1;
  }

  Mat comparison;

  InspectionResult inspection = inspectNut(image, comparison);

  if (!inspection.processingOk) {
    cerr << "Error: nut not found" << "\n";
    return -1;
  }

  if (comparison.empty()) {
    cerr << "Comparison image couldn't be created!" << "\n";
    return -1;
  }

  cout << "Perimeter: " << inspection.perimeter << "\n";
  cout << "Ring pixels: " << inspection.ringPixels << "\n";
  cout << "Color pixels: " << inspection.colorPixels << "\n";
  cout << "Result: " << (inspection.isDefective ? "DEFECT" : "OK") << "\n";

  // saved next to the program (build/), handy for the README images
  if (!imwrite("nut_result.png", comparison)) {
    cerr << "Could not save the result.\n";
    return -1;
  }

  imshow("Result", comparison);
  waitKey(0);
  return 0;
}
