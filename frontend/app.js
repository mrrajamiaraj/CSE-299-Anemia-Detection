// On your own machine the page talks to a local API; anywhere else it uses the hosted one.
const LOCAL_HOSTS = ["localhost", "127.0.0.1", ""];
const API_BASE_URL = LOCAL_HOSTS.includes(location.hostname)
  ? "http://127.0.0.1:8000"
  : "https://cbc-api.fly.dev";

const TYPICAL_RESULT = {
  WBC: 7.0, LYMp: 30, NEUTp: 62, LYMn: 2.1, NEUTn: 4.3, RBC: 4.9, HGB: 14.5,
  HCT: 43, MCV: 88, MCH: 29.5, MCHC: 33.5, PLT: 250, PDW: 14, PCT: 0.25,
};

const byId = (id) => document.getElementById(id);
const form = byId("cbc-form");
const submitButton = byId("predict-btn");
const errorBox = byId("form-error");
const resultBlock = byId("result");
const modal = byId("modal");
const modalClose = byId("modal-close");
let lastFocused = null;

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.toggle("hidden", !message);
}

function openModal() {
  lastFocused = submitButton; // disabled while the request runs, so activeElement would be lost
  modal.classList.remove("hidden");
  modalClose.focus();
}

function closeModal() {
  if (modal.classList.contains("hidden")) return;
  modal.classList.add("hidden");
  lastFocused?.focus();
}

modalClose.addEventListener("click", closeModal);
modal.addEventListener("click", (event) => { if (event.target === modal) closeModal(); });
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeModal(); });

function probabilityTable(probabilities) {
  const table = document.createElement("table");
  table.className = "table";
  table.createTHead().innerHTML = "<tr><th scope=\"col\">Class</th><th scope=\"col\">Share of trees</th></tr>";
  const body = table.createTBody();
  Object.entries(probabilities)
    .sort(([, a], [, b]) => b - a)
    .forEach(([name, value]) => {
      const row = body.insertRow();
      row.insertCell().textContent = name;
      row.insertCell().textContent = `${(value * 100).toFixed(1)}%`;
    });
  return table;
}

function showResult(data) {
  for (const prefix of ["", "modal-"]) {
    byId(prefix ? "modal-pred-class" : "predicted-class").textContent = data.predicted_class;
    byId(`${prefix}proba-table-wrap`).replaceChildren(probabilityTable(data.probabilities));
  }
  resultBlock.classList.remove("hidden");
  openModal();
}

// FastAPI reports validation problems as a list; turn it into one readable sentence.
async function readError(response) {
  try {
    const { detail } = await response.json();
    if (Array.isArray(detail)) {
      return detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join(". ");
    }
    return detail ?? `The server answered ${response.status}.`;
  } catch {
    return `The server answered ${response.status}.`;
  }
}

byId("sample-btn").addEventListener("click", () => {
  for (const [name, value] of Object.entries(TYPICAL_RESULT)) form.elements[name].value = value;
  showError("");
});

form.addEventListener("reset", () => {
  showError("");
  resultBlock.classList.add("hidden");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");
  const payload = Object.fromEntries([...new FormData(form)].map(([key, value]) => [key, Number(value)]));

  submitButton.disabled = true;
  submitButton.textContent = "Predicting…";
  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      showError(await readError(response));
      return;
    }
    showResult(await response.json());
  } catch {
    showError(`Could not reach the prediction API at ${API_BASE_URL}. Check that it is running.`);
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Predict";
  }
});
