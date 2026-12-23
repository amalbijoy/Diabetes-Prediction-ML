import { useState, useEffect, useRef } from "react";
import "@/App.css";
import axios from "axios";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Separator } from "@/components/ui/separator";

const BACKEND_URL = (
  process.env.REACT_APP_BACKEND_URL || "http://localhost:8001"
).replace(/\/+$/, "");
const API = `${BACKEND_URL}/api`;
const REQUEST_TIMEOUT_MS = 15000;

const FEATURE_FIELDS = [
  {
    name: "pregnancies",
    label: "Pregnancies",
    min: 0,
    max: 20,
    step: "1",
    testId: "input-pregnancies",
  },
  {
    name: "glucose",
    label: "Glucose (mg/dL)",
    min: 0,
    max: 300,
    step: "0.1",
    testId: "input-glucose",
  },
  {
    name: "blood_pressure",
    label: "Blood Pressure (mm Hg)",
    min: 0,
    max: 200,
    step: "0.1",
    testId: "input-blood-pressure",
  },
  {
    name: "skin_thickness",
    label: "Skin Thickness (mm)",
    min: 0,
    max: 100,
    step: "0.1",
    testId: "input-skin-thickness",
  },
  {
    name: "insulin",
    label: "Insulin (μU/mL)",
    min: 0,
    max: 1000,
    step: "0.1",
    testId: "input-insulin",
  },
  {
    name: "bmi",
    label: "BMI",
    min: 0,
    max: 80,
    step: "0.1",
    testId: "input-bmi",
  },
  {
    name: "diabetes_pedigree_function",
    label: "Diabetes Pedigree Function",
    min: 0,
    max: 5,
    step: "0.001",
    testId: "input-diabetes-pedigree",
  },
  {
    name: "age",
    label: "Age (years)",
    min: 0,
    max: 120,
    step: "1",
    testId: "input-age",
  },
];

const INITIAL_FORM_DATA = {
  pregnancies: "",
  glucose: "",
  blood_pressure: "",
  skin_thickness: "",
  insulin: "",
  bmi: "",
  diabetes_pedigree_function: "",
  age: "",
};

const MODEL_SECTIONS = [
  {
    key: "logistic_regression",
    title: "Logistic Regression",
    metricsTestId: "logistic-regression-metrics",
    resultTestId: "logistic-regression-result",
  },
  {
    key: "random_forest",
    title: "Random Forest",
    metricsTestId: "random-forest-metrics",
    resultTestId: "random-forest-result",
  },
];

function isValidMetricsResponse(data) {
  const required = ["accuracy", "precision", "recall", "f1_score", "roc_auc"];
  return Boolean(
    data &&
      MODEL_SECTIONS.every(({ key }) => {
        const entry = data[key];
        return entry && required.every((metric) => Number.isFinite(entry[metric]));
      })
  );
}

function isValidPredictionResponse(data) {
  return Boolean(
    data &&
      MODEL_SECTIONS.every(({ key }) => {
        const entry = data[key];
        return (
          entry &&
          (entry.prediction === 0 || entry.prediction === 1) &&
          typeof entry.result === "string" &&
          Number.isFinite(entry.probability_no_diabetes) &&
          Number.isFinite(entry.probability_diabetes)
        );
      })
  );
}

function formatProbability(value) {
  if (!Number.isFinite(value)) {
    return "N/A";
  }
  return `${(value * 100).toFixed(2)}%`;
}

function extractErrorMessage(err, fallback) {
  const detail = err?.response?.data?.detail;
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => item?.msg)
      .filter((msg) => typeof msg === "string" && msg.trim());
    if (messages.length > 0) {
      return `Invalid input: ${messages.join("; ")}`;
    }
  }
  return fallback;
}

function App() {
  const [formData, setFormData] = useState(INITIAL_FORM_DATA);
  const [metrics, setMetrics] = useState(null);
  const [metricsError, setMetricsError] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const predictionControllerRef = useRef(null);
  const predictionRequestIdRef = useRef(0);

  const cancelPendingPrediction = () => {
    predictionRequestIdRef.current += 1;
    if (predictionControllerRef.current) {
      predictionControllerRef.current.abort();
      predictionControllerRef.current = null;
    }
  };

  useEffect(() => {
    const controller = new AbortController();

    const fetchMetrics = async () => {
      try {
        const response = await axios.get(`${API}/models/metrics`, {
          signal: controller.signal,
          timeout: REQUEST_TIMEOUT_MS,
        });
        if (controller.signal.aborted) {
          return;
        }
        if (!isValidMetricsResponse(response.data)) {
          throw new Error("Unexpected metrics response shape");
        }
        setMetrics(response.data);
        setMetricsError(null);
      } catch (err) {
        if (
          controller.signal.aborted ||
          axios.isCancel(err) ||
          err?.code === "ERR_CANCELED"
        ) {
          return;
        }
        console.error("Error fetching metrics:", err);
        setMetricsError(
          extractErrorMessage(err, "Failed to load model metrics. Ensure the backend is running.")
        );
      }
    };

    fetchMetrics();

    return () => {
      controller.abort();
      predictionRequestIdRef.current += 1;
      if (predictionControllerRef.current) {
        predictionControllerRef.current.abort();
        predictionControllerRef.current = null;
      }
    };
  }, []);

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    cancelPendingPrediction();
    setFormData((prev) => ({ ...prev, [name]: value }));
    setPrediction(null);
    setError(null);
    setLoading(false);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    const payload = {};
    for (const field of FEATURE_FIELDS) {
      const rawValue = formData[field.name];
      const numericValue = Number(rawValue);
      if (
        String(rawValue).trim() === "" ||
        !Number.isFinite(numericValue) ||
        numericValue < field.min ||
        numericValue > field.max
      ) {
        cancelPendingPrediction();
        setLoading(false);
        setPrediction(null);
        setError(
          `Please enter a valid number for ${field.label} between ${field.min} and ${field.max}.`
        );
        return;
      }
      payload[field.name] = numericValue;
    }

    if (predictionControllerRef.current) {
      predictionControllerRef.current.abort();
    }
    const controller = new AbortController();
    predictionControllerRef.current = controller;
    const requestId = ++predictionRequestIdRef.current;

    setLoading(true);
    setError(null);
    setPrediction(null);

    const isActiveRequest = () =>
      predictionRequestIdRef.current === requestId &&
      !controller.signal.aborted &&
      predictionControllerRef.current === controller;

    try {
      const response = await axios.post(`${API}/predict`, payload, {
        signal: controller.signal,
        timeout: REQUEST_TIMEOUT_MS,
      });
      if (!isActiveRequest()) {
        return;
      }
      if (!isValidPredictionResponse(response.data)) {
        throw new Error("Unexpected prediction response shape");
      }
      setPrediction(response.data);
    } catch (err) {
      if (
        !isActiveRequest() ||
        axios.isCancel(err) ||
        err?.code === "ERR_CANCELED"
      ) {
        return;
      }
      console.error("Prediction error:", err);
      setError(
        extractErrorMessage(err, "Failed to make prediction. Please check your inputs.")
      );
    } finally {
      if (isActiveRequest()) {
        predictionControllerRef.current = null;
        setLoading(false);
      }
    }
  };

  const handleReset = () => {
    cancelPendingPrediction();
    setFormData(INITIAL_FORM_DATA);
    setPrediction(null);
    setError(null);
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-gray-50 py-8 px-4">
      <div className="max-w-6xl mx-auto">
        <header className="text-center mb-8">
          <h1 className="text-3xl font-bold text-gray-900 mb-2">
            Diabetes Prediction System
          </h1>
          <p className="text-gray-600">Machine Learning Model Comparison</p>
        </header>

        <main>
          {metricsError && (
            <Alert variant="destructive" className="mb-8" data-testid="metrics-error-alert">
              <AlertDescription>{metricsError}</AlertDescription>
            </Alert>
          )}

          {metrics && (
            <Card className="mb-8" data-testid="model-metrics-card">
              <CardHeader>
                <CardTitle>
                  <h2>Model Performance Metrics</h2>
                </CardTitle>
                <CardDescription>
                  Comparison of Logistic Regression and Random Forest models on Pima Indians Diabetes Dataset
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {MODEL_SECTIONS.map(({ key, title, metricsTestId }) => (
                    <div key={key} data-testid={metricsTestId}>
                      <h3 className="font-semibold text-lg mb-3">{title}</h3>
                      <div className="space-y-2">
                        <div className="flex justify-between">
                          <span className="text-gray-600">Accuracy:</span>
                          <span className="font-medium">{metrics[key].accuracy}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-600">Precision:</span>
                          <span className="font-medium">{metrics[key].precision}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-600">Recall:</span>
                          <span className="font-medium">{metrics[key].recall}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-600">F1-Score:</span>
                          <span className="font-medium">{metrics[key].f1_score}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-600">ROC-AUC:</span>
                          <span className="font-medium">{metrics[key].roc_auc}</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card data-testid="prediction-form-card">
              <CardHeader>
                <CardTitle>
                  <h2 id="patient-form-heading">Enter Patient Data</h2>
                </CardTitle>
                <CardDescription>
                  Fill in the medical parameters for prediction
                </CardDescription>
              </CardHeader>
              <CardContent>
                <form
                  onSubmit={handleSubmit}
                  aria-labelledby="patient-form-heading"
                  className="space-y-4"
                >
                  {FEATURE_FIELDS.map((field) => {
                    const hintId = `${field.name}-hint`;
                    return (
                      <div key={field.name}>
                        <div className="flex items-baseline justify-between mb-1">
                          <Label htmlFor={field.name}>{field.label}</Label>
                          <span id={hintId} className="text-xs text-gray-600">
                            {field.min}–{field.max}
                          </span>
                        </div>
                        <Input
                          id={field.name}
                          name={field.name}
                          type="number"
                          min={field.min}
                          max={field.max}
                          step={field.step}
                          value={formData[field.name]}
                          onChange={handleInputChange}
                          aria-describedby={hintId}
                          required
                          data-testid={field.testId}
                        />
                      </div>
                    );
                  })}
                  <div className="flex gap-2">
                    <Button
                      type="submit"
                      disabled={loading}
                      className="flex-1"
                      data-testid="predict-button"
                    >
                      {loading ? "Predicting..." : "Predict"}
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      onClick={handleReset}
                      data-testid="reset-button"
                    >
                      Reset
                    </Button>
                  </div>
                </form>
              </CardContent>
            </Card>

            <div className="space-y-6">
              {error && (
                <Alert variant="destructive" data-testid="error-alert">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div role="status" aria-live="polite" aria-atomic="true">
                {prediction && (
                  <Card data-testid="prediction-results-card">
                    <CardHeader>
                      <CardTitle>
                        <h2>Prediction Results</h2>
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-6">
                      {MODEL_SECTIONS.map(({ key, title, resultTestId }, index) => (
                        <div key={key}>
                          {index > 0 && <Separator className="mb-6" />}
                          <div data-testid={resultTestId}>
                            <h3 className="font-semibold text-lg mb-3">{title}</h3>
                            <div className="space-y-2">
                              <div className="flex justify-between">
                                <span className="text-gray-600">Result:</span>
                                <span
                                  className={`font-bold ${
                                    prediction[key].prediction === 1
                                      ? "text-red-700"
                                      : "text-green-700"
                                  }`}
                                >
                                  {prediction[key].result}
                                </span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-gray-600">
                                  Probability (No Diabetes):
                                </span>
                                <span className="font-medium">
                                  {formatProbability(
                                    prediction[key].probability_no_diabetes
                                  )}
                                </span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-gray-600">
                                  Probability (Diabetes):
                                </span>
                                <span className="font-medium">
                                  {formatProbability(
                                    prediction[key].probability_diabetes
                                  )}
                                </span>
                              </div>
                            </div>
                          </div>
                        </div>
                      ))}
                    </CardContent>
                  </Card>
                )}
              </div>
            </div>
          </div>
        </main>

        <footer className="mt-8 text-center text-xs text-gray-600">
          Educational demonstration only — not a medical device or clinical diagnostic tool.
        </footer>
      </div>
    </div>
  );
}

export default App;
