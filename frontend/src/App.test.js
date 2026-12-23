/* global describe, test, expect, beforeEach, afterEach, jest */
import { act } from "react";
import { createRoot } from "react-dom/client";
import axios from "axios";
import App from "./App";

jest.mock("axios", () => ({
  __esModule: true,
  default: {
    get: jest.fn(),
    post: jest.fn(),
    isCancel: jest.fn((err) => Boolean(err && err.code === "ERR_CANCELED")),
  },
}));

const VALID_METRICS = {
  logistic_regression: {
    accuracy: 0.7143,
    precision: 0.6087,
    recall: 0.5185,
    f1_score: 0.56,
    roc_auc: 0.823,
  },
  random_forest: {
    accuracy: 0.7597,
    precision: 0.6809,
    recall: 0.5926,
    f1_score: 0.6337,
    roc_auc: 0.8147,
  },
};

const SAMPLE_INPUTS = {
  "input-pregnancies": "6",
  "input-glucose": "148",
  "input-blood-pressure": "72",
  "input-skin-thickness": "35",
  "input-insulin": "0",
  "input-bmi": "33.6",
  "input-diabetes-pedigree": "0.627",
  "input-age": "50",
};

const DIABETIC_PREDICTION = {
  logistic_regression: {
    prediction: 1,
    probability_no_diabetes: 0.25,
    probability_diabetes: 0.75,
    result: "Diabetic",
  },
  random_forest: {
    prediction: 1,
    probability_no_diabetes: 0.2,
    probability_diabetes: 0.8,
    result: "Diabetic",
  },
};

const NON_DIABETIC_PREDICTION = {
  logistic_regression: {
    prediction: 0,
    probability_no_diabetes: 0.88,
    probability_diabetes: 0.12,
    result: "Not Diabetic",
  },
  random_forest: {
    prediction: 0,
    probability_no_diabetes: 0.91,
    probability_diabetes: 0.09,
    result: "Not Diabetic",
  },
};

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function setInputValue(input, value) {
  const valueSetter = Object.getOwnPropertyDescriptor(
    window.HTMLInputElement.prototype,
    "value"
  ).set;
  valueSetter.call(input, value);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

async function fillPatientForm(container, values = SAMPLE_INPUTS) {
  await act(async () => {
    for (const [testId, value] of Object.entries(values)) {
      const input = container.querySelector(`[data-testid="${testId}"]`);
      expect(input).not.toBeNull();
      setInputValue(input, value);
    }
  });
}

async function submitForm(container) {
  const form = container.querySelector("form");
  expect(form).not.toBeNull();
  await act(async () => {
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  });
}

describe("App prediction request lifecycle", () => {
  let container;
  let root;
  let previousActEnv;
  let consoleErrorSpy;

  beforeEach(() => {
    previousActEnv = globalThis.IS_REACT_ACT_ENVIRONMENT;
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;

    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);

    jest.clearAllMocks();
    axios.isCancel.mockImplementation((err) =>
      Boolean(err && err.code === "ERR_CANCELED")
    );
    axios.get.mockResolvedValue({ data: VALID_METRICS });
    consoleErrorSpy = jest.spyOn(console, "error").mockImplementation(() => {});
  });

  afterEach(async () => {
    if (root) {
      await act(async () => {
        root.unmount();
      });
      root = null;
    }
    if (container && container.parentNode) {
      container.parentNode.removeChild(container);
    }
    container = null;
    if (consoleErrorSpy) {
      consoleErrorSpy.mockRestore();
      consoleErrorSpy = null;
    }
    globalThis.IS_REACT_ACT_ENVIRONMENT = previousActEnv;
  });

  async function renderApp() {
    await act(async () => {
      root.render(<App />);
    });
  }

  test("aborts an in-flight prediction and ignores its stale response when inputs change", async () => {
    const firstRequest = createDeferred();
    const secondRequest = createDeferred();
    axios.post
      .mockReturnValueOnce(firstRequest.promise)
      .mockReturnValueOnce(secondRequest.promise);

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    expect(axios.post).toHaveBeenCalledTimes(1);
    const firstSignal = axios.post.mock.calls[0][2].signal;
    expect(firstSignal.aborted).toBe(false);

    const predictButton = container.querySelector('[data-testid="predict-button"]');
    expect(predictButton.disabled).toBe(true);
    expect(predictButton.textContent).toBe("Predicting...");

    // Edit input while the first request is still in flight.
    const glucoseInput = container.querySelector('[data-testid="input-glucose"]');
    await act(async () => {
      setInputValue(glucoseInput, "90");
    });

    expect(firstSignal.aborted).toBe(true);
    expect(predictButton.disabled).toBe(false);
    expect(predictButton.textContent).toBe("Predict");
    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();
    expect(container.querySelector('[data-testid="error-alert"]')).toBeNull();

    // Even if the canceled earlier request resolves late, stale results must not render.
    await act(async () => {
      firstRequest.resolve({ data: DIABETIC_PREDICTION });
      await firstRequest.promise;
    });

    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();
    expect(container.querySelector('[data-testid="error-alert"]')).toBeNull();

    // Submitting with updated inputs should display the fresh prediction.
    await submitForm(container);
    expect(axios.post).toHaveBeenCalledTimes(2);
    expect(axios.post.mock.calls[1][1].glucose).toBe(90);

    await act(async () => {
      secondRequest.resolve({ data: NON_DIABETIC_PREDICTION });
      await secondRequest.promise;
    });

    const resultsCard = container.querySelector(
      '[data-testid="prediction-results-card"]'
    );
    expect(resultsCard).not.toBeNull();
    expect(resultsCard.textContent).toContain("Not Diabetic");
    expect(predictButton.disabled).toBe(false);
  });

  test("ignores a late error from an earlier prediction after inputs change", async () => {
    const firstRequest = createDeferred();
    axios.post.mockReturnValueOnce(firstRequest.promise);

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const glucoseInput = container.querySelector('[data-testid="input-glucose"]');
    await act(async () => {
      setInputValue(glucoseInput, "95");
    });

    await act(async () => {
      firstRequest.reject(new Error("Network error"));
      await firstRequest.promise.catch(() => {});
    });

    expect(container.querySelector('[data-testid="error-alert"]')).toBeNull();
    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();
    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });

  test("clears stale prediction results when inputs change after completion", async () => {
    axios.post.mockResolvedValueOnce({ data: DIABETIC_PREDICTION });

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const resultsCard = container.querySelector(
      '[data-testid="prediction-results-card"]'
    );
    expect(resultsCard).not.toBeNull();
    expect(resultsCard.textContent).toContain("Diabetic");

    const ageInput = container.querySelector('[data-testid="input-age"]');
    await act(async () => {
      setInputValue(ageInput, "30");
    });

    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();
  });

  test("clears a stale prediction error when inputs change", async () => {
    axios.post.mockRejectedValueOnce(new Error("Backend unavailable"));

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const errorAlert = container.querySelector('[data-testid="error-alert"]');
    expect(errorAlert).not.toBeNull();
    expect(errorAlert.textContent).toContain("Failed to make prediction");

    const glucoseInput = container.querySelector('[data-testid="input-glucose"]');
    await act(async () => {
      setInputValue(glucoseInput, "110");
    });

    expect(container.querySelector('[data-testid="error-alert"]')).toBeNull();
  });

  test("keeps a newer in-flight prediction active when an earlier canceled request settles late", async () => {
    const firstRequest = createDeferred();
    const secondRequest = createDeferred();
    axios.post
      .mockReturnValueOnce(firstRequest.promise)
      .mockReturnValueOnce(secondRequest.promise);

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const glucoseInput = container.querySelector('[data-testid="input-glucose"]');
    await act(async () => {
      setInputValue(glucoseInput, "85");
    });

    await submitForm(container);
    const predictButton = container.querySelector('[data-testid="predict-button"]');
    expect(predictButton.disabled).toBe(true);

    // Late resolution of the first request must not clear loading or show stale data.
    await act(async () => {
      firstRequest.resolve({ data: DIABETIC_PREDICTION });
      await firstRequest.promise;
    });

    expect(predictButton.disabled).toBe(true);
    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();

    await act(async () => {
      secondRequest.resolve({ data: NON_DIABETIC_PREDICTION });
      await secondRequest.promise;
    });

    expect(predictButton.disabled).toBe(false);
    const resultsCard = container.querySelector(
      '[data-testid="prediction-results-card"]'
    );
    expect(resultsCard).not.toBeNull();
    expect(resultsCard.textContent).toContain("Not Diabetic");
  });

  test("aborts an in-flight prediction and ignores its late response on reset", async () => {
    const firstRequest = createDeferred();
    axios.post.mockReturnValueOnce(firstRequest.promise);

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const signal = axios.post.mock.calls[0][2].signal;
    const resetButton = container.querySelector('[data-testid="reset-button"]');
    await act(async () => {
      resetButton.click();
    });

    expect(signal.aborted).toBe(true);
    expect(
      container.querySelector('[data-testid="input-glucose"]').value
    ).toBe("");
    expect(
      container.querySelector('[data-testid="predict-button"]').disabled
    ).toBe(false);

    await act(async () => {
      firstRequest.resolve({ data: DIABETIC_PREDICTION });
      await firstRequest.promise;
    });

    expect(
      container.querySelector('[data-testid="prediction-results-card"]')
    ).toBeNull();
  });

  test("aborts an in-flight prediction and ignores late resolution after unmount", async () => {
    const firstRequest = createDeferred();
    axios.post.mockReturnValueOnce(firstRequest.promise);

    await renderApp();
    await fillPatientForm(container);
    await submitForm(container);

    const signal = axios.post.mock.calls[0][2].signal;

    await act(async () => {
      root.unmount();
    });
    root = null;

    expect(signal.aborted).toBe(true);

    await act(async () => {
      firstRequest.resolve({ data: DIABETIC_PREDICTION });
      await firstRequest.promise;
    });

    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });
});
