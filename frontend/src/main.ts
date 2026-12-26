type FeatureKey =
  | "Age"
  | "Income"
  | "Total_Spending"
  | "NumWebPurchases"
  | "NumStorePurchases"
  | "NumWebVisitsMonth"
  | "Recency";

interface FeatureDefinition {
  key: FeatureKey;
  label: string;
  description: string;
  placeholder: string;
  min: number;
  max: number;
  step: string;
  integerOnly: boolean;
}

interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  scaler_loaded: boolean;
  n_clusters: number | null;
  feature_names: string[];
  message: string;
}

interface PredictionResponse {
  cluster_id: number;
  cluster_label: string;
  inputs: Record<FeatureKey, number>;
  explanation: string;
}

interface FastApiValidationDetail {
  loc?: Array<string | number>;
  msg?: string;
}

interface FastApiErrorResponse {
  detail?: string | FastApiValidationDetail[];
}

// Ordered identically to scaler.feature_names_in_ discovered from scaler.pkl
const FEATURES: readonly FeatureDefinition[] = [
  {
    key: "Age",
    label: "Age",
    description: "Years (2025 - Year_Birth). Dataset range: 29–132.",
    placeholder: "e.g. 55",
    min: 1,
    max: 150,
    step: "1",
    integerOnly: true,
  },
  {
    key: "Income",
    label: "Annual Income",
    description: "Household annual income. Dataset range: 1,730–666,666.",
    placeholder: "e.g. 58138",
    min: 0,
    max: 10_000_000,
    step: "any",
    integerOnly: false,
  },
  {
    key: "Total_Spending",
    label: "Total Spending",
    description: "Sum of Wines, Fruits, Meat, Fish, Sweet & Gold. Dataset range: 5–2,525.",
    placeholder: "e.g. 607",
    min: 0,
    max: 1_000_000,
    step: "any",
    integerOnly: false,
  },
  {
    key: "NumWebPurchases",
    label: "Web Purchases",
    description: "Purchases made via the website. Dataset range: 0–27.",
    placeholder: "e.g. 4",
    min: 0,
    max: 1000,
    step: "1",
    integerOnly: true,
  },
  {
    key: "NumStorePurchases",
    label: "Store Purchases",
    description: "Purchases made in physical stores. Dataset range: 0–13.",
    placeholder: "e.g. 6",
    min: 0,
    max: 1000,
    step: "1",
    integerOnly: true,
  },
  {
    key: "NumWebVisitsMonth",
    label: "Web Visits / Month",
    description: "Website visits in the last month. Dataset range: 0–20.",
    placeholder: "e.g. 5",
    min: 0,
    max: 1000,
    step: "1",
    integerOnly: true,
  },
  {
    key: "Recency",
    label: "Recency (Days)",
    description: "Days since the customer's last purchase. Dataset range: 0–99.",
    placeholder: "e.g. 49",
    min: 0,
    max: 3650,
    step: "1",
    integerOnly: true,
  },
];

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

let isSubmitting = false;
let knownClusterCount: number | null = null;

function requireElement<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Required element #${id} not found.`);
  }
  return el as T;
}

const formEl = requireElement<HTMLFormElement>("prediction-form");
const formFieldsEl = requireElement<HTMLDivElement>("form-fields");
const formErrorEl = requireElement<HTMLDivElement>("form-error");
const predictBtn = requireElement<HTMLButtonElement>("predict-btn");
const predictBtnLabel = requireElement<HTMLSpanElement>("predict-btn-label");
const predictBtnSpinner = predictBtn.querySelector<HTMLSpanElement>(".btn-spinner");
const resetBtn = requireElement<HTMLButtonElement>("reset-btn");

const statusPillEl = requireElement<HTMLDivElement>("service-status");
const statusTextEl = requireElement<HTMLSpanElement>("service-status-text");

const resultEmptyEl = requireElement<HTMLDivElement>("result-empty");
const resultLoadingEl = requireElement<HTMLDivElement>("result-loading");
const resultContentEl = requireElement<HTMLDivElement>("result-content");
const resultClusterLabelEl = requireElement<HTMLDivElement>("result-cluster-label");
const resultClusterMetaEl = requireElement<HTMLParagraphElement>("result-cluster-meta");
const resultExplanationEl = requireElement<HTMLParagraphElement>("result-explanation");
const resultInputsListEl = requireElement<HTMLDListElement>("result-inputs-list");

const inputElements = new Map<FeatureKey, HTMLInputElement>();
const fieldErrorElements = new Map<FeatureKey, HTMLParagraphElement>();

function buildFormFields(): void {
  const fragment = document.createDocumentFragment();

  for (const feature of FEATURES) {
    const group = document.createElement("div");
    group.className = "field-group";

    const labelRow = document.createElement("div");
    labelRow.className = "field-label-row";

    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = `field-${feature.key}`;
    label.textContent = feature.label;

    const keyTag = document.createElement("span");
    keyTag.className = "field-key";
    keyTag.textContent = feature.key;

    labelRow.append(label, keyTag);

    const input = document.createElement("input");
    input.id = `field-${feature.key}`;
    input.name = feature.key;
    input.type = "number";
    input.className = "field-input";
    input.required = true;
    input.min = String(feature.min);
    input.max = String(feature.max);
    input.step = feature.step;
    input.placeholder = feature.placeholder;
    input.inputMode = feature.integerOnly ? "numeric" : "decimal";
    input.setAttribute("aria-describedby", `help-${feature.key} error-${feature.key}`);

    const help = document.createElement("p");
    help.id = `help-${feature.key}`;
    help.className = "field-help";
    help.textContent = feature.description;

    const error = document.createElement("p");
    error.id = `error-${feature.key}`;
    error.className = "field-error";

    input.addEventListener("input", () => {
      clearFieldError(feature.key);
      hideFormError();
    });

    group.append(labelRow, input, help, error);
    fragment.append(group);

    inputElements.set(feature.key, input);
    fieldErrorElements.set(feature.key, error);
  }

  formFieldsEl.replaceChildren(fragment);
}

function setServiceStatus(state: "checking" | "online" | "offline", text: string): void {
  statusPillEl.classList.remove("status-checking", "status-online", "status-offline");
  statusPillEl.classList.add(`status-${state}`);
  statusTextEl.textContent = text;
}

async function checkServiceHealth(): Promise<void> {
  setServiceStatus("checking", "Checking service...");
  try {
    const response = await fetch(`${API_BASE_URL}/api/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    if (!response.ok) {
      setServiceStatus("offline", "Service Unavailable");
      return;
    }

    const data = (await response.json()) as HealthResponse;
    knownClusterCount = data.n_clusters;

    if (data.status === "ok" && data.model_loaded && data.scaler_loaded) {
      setServiceStatus("online", "Service Online");
    } else {
      setServiceStatus("offline", "Model Not Loaded");
    }
  } catch {
    setServiceStatus("offline", "Service Offline");
  }
}

function setFieldError(key: FeatureKey, message: string): void {
  const input = inputElements.get(key);
  const error = fieldErrorElements.get(key);
  input?.classList.add("is-invalid");
  if (error) error.textContent = message;
}

function clearFieldError(key: FeatureKey): void {
  const input = inputElements.get(key);
  const error = fieldErrorElements.get(key);
  input?.classList.remove("is-invalid");
  if (error) error.textContent = "";
}

function clearAllFieldErrors(): void {
  for (const feature of FEATURES) {
    clearFieldError(feature.key);
  }
}

function showFormError(message: string): void {
  formErrorEl.textContent = message;
  formErrorEl.classList.remove("hidden");
}

function hideFormError(): void {
  formErrorEl.textContent = "";
  formErrorEl.classList.add("hidden");
}

function setSubmittingState(loading: boolean): void {
  isSubmitting = loading;
  predictBtn.disabled = loading;
  resetBtn.disabled = loading;
  predictBtnLabel.textContent = loading ? "Predicting..." : "Predict Customer Segment";
  predictBtnSpinner?.classList.toggle("hidden", !loading);

  if (loading) {
    resultEmptyEl.classList.add("hidden");
    resultContentEl.classList.add("hidden");
    resultLoadingEl.classList.remove("hidden");
  } else {
    resultLoadingEl.classList.add("hidden");
  }
}

function collectAndValidateInputs(): Record<FeatureKey, number> | null {
  clearAllFieldErrors();
  hideFormError();

  const payload = {} as Record<FeatureKey, number>;
  let isValid = true;

  for (const feature of FEATURES) {
    const input = inputElements.get(feature.key);
    const raw = input?.value.trim() ?? "";

    if (raw === "") {
      setFieldError(feature.key, `${feature.label} is required.`);
      isValid = false;
      continue;
    }

    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      setFieldError(feature.key, `Enter a valid number for ${feature.label}.`);
      isValid = false;
      continue;
    }

    if (feature.integerOnly && !Number.isInteger(parsed)) {
      setFieldError(feature.key, `${feature.label} must be a whole number.`);
      isValid = false;
      continue;
    }

    if (parsed < feature.min || parsed > feature.max) {
      setFieldError(feature.key, `Value must be between ${feature.min} and ${feature.max}.`);
      isValid = false;
      continue;
    }

    payload[feature.key] = parsed;
  }

  if (!isValid) {
    showFormError("Please fix the highlighted fields before predicting.");
    return null;
  }

  return payload;
}

function formatInputValue(value: number): string {
  return Number.isInteger(value)
    ? value.toLocaleString("en-US")
    : value.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

function formatApiError(status: number, body: FastApiErrorResponse | null): string {
  if (body?.detail) {
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      return body.detail
        .map((item) => {
          const field = item.loc ? item.loc[item.loc.length - 1] : undefined;
          return field ? `${String(field)}: ${item.msg ?? "Invalid value"}` : (item.msg ?? "Invalid value");
        })
        .join(" | ");
    }
  }
  return `Request failed with status ${status}. Please try again.`;
}

function renderPredictionResult(data: PredictionResponse): void {
  resultClusterLabelEl.textContent = data.cluster_label;
  resultClusterMetaEl.textContent =
    knownClusterCount !== null
      ? `Cluster ID: ${data.cluster_id} (${knownClusterCount} clusters total)`
      : `Cluster ID: ${data.cluster_id}`;
  resultExplanationEl.textContent = data.explanation;

  const fragment = document.createDocumentFragment();
  for (const feature of FEATURES) {
    const row = document.createElement("div");
    row.className = "summary-row";

    const dt = document.createElement("dt");
    dt.textContent = feature.label;

    const dd = document.createElement("dd");
    dd.textContent = formatInputValue(data.inputs[feature.key]);

    row.append(dt, dd);
    fragment.append(row);
  }
  resultInputsListEl.replaceChildren(fragment);

  resultEmptyEl.classList.add("hidden");
  resultLoadingEl.classList.add("hidden");
  resultContentEl.classList.remove("hidden");
}

async function handleSubmit(event: SubmitEvent): Promise<void> {
  event.preventDefault();
  if (isSubmitting) return;

  const payload = collectAndValidateInputs();
  if (!payload) return;

  setSubmittingState(true);

  try {
    const response = await fetch(`${API_BASE_URL}/api/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let errorBody: FastApiErrorResponse | null = null;
      try {
        errorBody = (await response.json()) as FastApiErrorResponse;
      } catch {
        errorBody = null;
      }
      showFormError(formatApiError(response.status, errorBody));
      resultEmptyEl.classList.remove("hidden");
      if (response.status >= 500) {
        setServiceStatus("offline", "Service Unavailable");
      }
      return;
    }

    const result = (await response.json()) as PredictionResponse;
    renderPredictionResult(result);
    setServiceStatus("online", "Service Online");
  } catch {
    showFormError(
      `Unable to reach the prediction API at ${API_BASE_URL}. Make sure the FastAPI backend is running.`
    );
    resultEmptyEl.classList.remove("hidden");
    setServiceStatus("offline", "Service Offline");
  } finally {
    setSubmittingState(false);
  }
}

function handleReset(): void {
  if (isSubmitting) return;
  formEl.reset();
  clearAllFieldErrors();
  hideFormError();
  resultContentEl.classList.add("hidden");
  resultLoadingEl.classList.add("hidden");
  resultEmptyEl.classList.remove("hidden");
  resultInputsListEl.replaceChildren();
}

buildFormFields();
formEl.addEventListener("submit", handleSubmit);
resetBtn.addEventListener("click", handleReset);
void checkServiceHealth();
