import argparse
from datetime import datetime
import json
import os
import sys

import httpx


class DiabetesPredictionTester:
    def __init__(self, base_url=None):
        resolved_url = base_url or os.environ.get(
            "API_BASE_URL", "http://localhost:8001"
        )
        self.base_url = resolved_url.rstrip("/")
        self.api_url = f"{self.base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1

        result = {
            "test_name": name,
            "success": success,
            "details": details,
            "timestamp": datetime.now().isoformat(),
        }
        self.test_results.append(result)

        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status} - {name}")
        if details:
            print(f"   Details: {details}")

    @staticmethod
    def _validate_prediction_payload(data):
        required_models = ["logistic_regression", "random_forest"]
        required_fields = [
            "prediction",
            "probability_no_diabetes",
            "probability_diabetes",
            "result",
        ]
        for model in required_models:
            if model not in data:
                return False
            entry = data[model]
            if any(field not in entry for field in required_fields):
                return False
            if entry["prediction"] not in (0, 1):
                return False
            expected_result = (
                "Diabetic" if entry["prediction"] == 1 else "Not Diabetic"
            )
            if entry["result"] != expected_result:
                return False
            if not (0.0 <= entry["probability_no_diabetes"] <= 1.0):
                return False
            if not (0.0 <= entry["probability_diabetes"] <= 1.0):
                return False
        return True

    def test_api_root(self):
        """Test API root endpoint"""
        try:
            response = httpx.get(f"{self.api_url}/", timeout=10)
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            if success:
                data = response.json()
                details += f", Response: {data}"
            self.log_test("API Root Endpoint", success, details)
            return success
        except Exception as e:
            self.log_test("API Root Endpoint", False, f"Error: {str(e)}")
            return False

    def test_model_metrics(self):
        """Test GET /api/models/metrics endpoint"""
        try:
            response = httpx.get(f"{self.api_url}/models/metrics", timeout=15)
            success = response.status_code == 200
            data = None

            if success:
                data = response.json()
                required_models = ["logistic_regression", "random_forest"]
                required_metrics = [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "roc_auc",
                ]

                structure_valid = all(
                    model in data
                    and all(metric in data[model] for metric in required_metrics)
                    for model in required_models
                )

                if structure_valid:
                    details = f"Status: {response.status_code}, Models: {list(data.keys())}"
                    details += f", LR Accuracy: {data['logistic_regression']['accuracy']}"
                    details += f", RF Accuracy: {data['random_forest']['accuracy']}"
                else:
                    success = False
                    details = f"Invalid structure: {data}"
            else:
                details = f"Status: {response.status_code}, Response: {response.text}"

            self.log_test("Model Metrics Endpoint", success, details)
            return success, data if success else None

        except Exception as e:
            self.log_test("Model Metrics Endpoint", False, f"Error: {str(e)}")
            return False, None

    def test_prediction_valid_input(self):
        """Test POST /api/predict with valid input"""
        try:
            test_data = {
                "pregnancies": 6,
                "glucose": 148,
                "blood_pressure": 72,
                "skin_thickness": 35,
                "insulin": 0,
                "bmi": 33.6,
                "diabetes_pedigree_function": 0.627,
                "age": 50,
            }

            response = httpx.post(
                f"{self.api_url}/predict",
                json=test_data,
                timeout=15,
            )

            success = response.status_code == 200
            data = None

            if success:
                data = response.json()
                if self._validate_prediction_payload(data):
                    lr_result = data["logistic_regression"]["result"]
                    rf_result = data["random_forest"]["result"]
                    details = (
                        f"Status: {response.status_code}, LR: {lr_result}, RF: {rf_result}"
                    )
                else:
                    success = False
                    details = f"Invalid prediction structure: {data}"
            else:
                details = f"Status: {response.status_code}, Response: {response.text}"

            self.log_test("Prediction Valid Input", success, details)
            return success, data if success else None

        except Exception as e:
            self.log_test("Prediction Valid Input", False, f"Error: {str(e)}")
            return False, None

    def test_prediction_edge_cases(self):
        """Test prediction with edge cases"""
        test_cases = [
            {
                "name": "All zeros",
                "data": {
                    "pregnancies": 0,
                    "glucose": 0,
                    "blood_pressure": 0,
                    "skin_thickness": 0,
                    "insulin": 0,
                    "bmi": 0,
                    "diabetes_pedigree_function": 0,
                    "age": 0,
                },
            },
            {
                "name": "High values",
                "data": {
                    "pregnancies": 15,
                    "glucose": 200,
                    "blood_pressure": 120,
                    "skin_thickness": 50,
                    "insulin": 300,
                    "bmi": 45,
                    "diabetes_pedigree_function": 2.0,
                    "age": 80,
                },
            },
        ]

        all_passed = True
        for test_case in test_cases:
            try:
                response = httpx.post(
                    f"{self.api_url}/predict",
                    json=test_case["data"],
                    timeout=15,
                )

                success = response.status_code == 200
                if success:
                    data = response.json()
                    if self._validate_prediction_payload(data):
                        details = (
                            f"Status: {response.status_code}, Case: {test_case['name']}"
                        )
                    else:
                        success = False
                        all_passed = False
                        details = f"Invalid prediction structure for {test_case['name']}: {data}"
                else:
                    details = f"Status: {response.status_code}, Case: {test_case['name']}, Error: {response.text}"
                    all_passed = False

                self.log_test(
                    f"Prediction Edge Case - {test_case['name']}", success, details
                )

            except Exception as e:
                self.log_test(
                    f"Prediction Edge Case - {test_case['name']}",
                    False,
                    f"Error: {str(e)}",
                )
                all_passed = False

        return all_passed

    def test_prediction_invalid_input(self):
        """Test prediction with invalid input"""
        invalid_cases = [
            (
                "Missing required fields",
                {"pregnancies": 6, "glucose": 148},
            ),
            (
                "Out-of-range age",
                {
                    "pregnancies": 0,
                    "glucose": 100,
                    "blood_pressure": 70,
                    "skin_thickness": 20,
                    "insulin": 80,
                    "bmi": 25,
                    "diabetes_pedigree_function": 0.3,
                    "age": 130,
                },
            ),
        ]

        all_passed = True
        for name, invalid_data in invalid_cases:
            try:
                response = httpx.post(
                    f"{self.api_url}/predict",
                    json=invalid_data,
                    timeout=15,
                )

                success = response.status_code == 422
                details = (
                    f"Status: {response.status_code} (Expected 422 for validation error)"
                )
                if not success:
                    all_passed = False

                self.log_test(f"Prediction Invalid Input - {name}", success, details)
            except Exception as e:
                self.log_test(
                    f"Prediction Invalid Input - {name}", False, f"Error: {str(e)}"
                )
                all_passed = False

        return all_passed

    def run_all_tests(self):
        """Run all backend tests"""
        print("🔍 Starting Diabetes Prediction API Tests...")
        print(f"Testing against: {self.base_url}")
        print("=" * 60)

        if not self.test_api_root():
            print("❌ API not accessible, stopping tests")
            return False

        metrics_success, _ = self.test_model_metrics()
        if not metrics_success:
            print("❌ Model metrics failed, stopping tests")
            return False

        prediction_success, _ = self.test_prediction_valid_input()
        if not prediction_success:
            print("❌ Basic prediction failed, stopping tests")
            return False

        self.test_prediction_edge_cases()
        self.test_prediction_invalid_input()

        print("\n" + "=" * 60)
        print(f"📊 Test Summary: {self.tests_passed}/{self.tests_run} tests passed")
        print(f"Success Rate: {(self.tests_passed / self.tests_run) * 100:.1f}%")

        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return True
        else:
            print("⚠️  Some tests failed")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Run live smoke tests against the Diabetes Prediction API."
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="API base URL (defaults to API_BASE_URL env var or http://localhost:8001).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON file path to write detailed test results.",
    )
    args = parser.parse_args()

    tester = DiabetesPredictionTester(base_url=args.base_url)
    success = tester.run_all_tests()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": {
                        "total_tests": tester.tests_run,
                        "passed_tests": tester.tests_passed,
                        "success_rate": (
                            (tester.tests_passed / tester.tests_run) * 100
                            if tester.tests_run > 0
                            else 0
                        ),
                        "timestamp": datetime.now().isoformat(),
                    },
                    "detailed_results": tester.test_results,
                },
                f,
                indent=2,
            )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
