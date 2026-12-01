/* Client-side inference & UI for ICT336 Group 130 (Pey Gourn).
 * Runs 100% in-browser using exact exported HistGradientBoosting weights
 * from model.joblib (assets/model_web.json). Zero user data is stored or transmitted.
 */

let BUNDLE = null;
let PRODUCTS_BY_ID = {};
let DEPT_STATS_MAP = {};

const PRESETS = {
  staple: {
    department: "dairy eggs",
    product_id: 84,
    order_number: 18,
    days_since_prior_order: 7,
    add_to_cart_order: 2,
    order_dow: 1,
    order_hour_of_day: 9,
  },
  weekend: {
    department: "frozen",
    product_id: 37,
    order_number: 4,
    days_since_prior_order: 21,
    add_to_cart_order: 12,
    order_dow: 6,
    order_hour_of_day: 20,
  },
  early: {
    department: "pantry",
    product_id: 17,
    order_number: 2,
    days_since_prior_order: 14,
    add_to_cart_order: 15,
    order_dow: 3,
    order_hour_of_day: 15,
  },
};

const deptEl = document.getElementById("department");
const prodSelectEl = document.getElementById("product_id_select");
const prodCustomEl = document.getElementById("product_id_custom");
const toggleCustomEl = document.getElementById("toggle-custom-pid");
const catalogWrap = document.getElementById("catalog-product-wrap");
const customWrap = document.getElementById("custom-pid-wrap");
const formEl = document.getElementById("predict-form");
const errorBanner = document.getElementById("error-banner");
const warningBanner = document.getElementById("warning-banner");

let activeCurveMode = "days";
let lastPredictionData = null;

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function titleCase(str) {
  return String(str).replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function parseIntStrict(raw, name, minVal, maxVal) {
  if (raw === null || raw === undefined || String(raw).trim() === "") {
    throw new Error(`${name} is required.`);
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    throw new Error(`${name} must be a valid number.`);
  }
  if (!Number.isInteger(num)) {
    throw new Error(`${name} must be a whole number.`);
  }
  if (num < minVal || num > maxVal) {
    throw new Error(`${name} must be between ${minVal} and ${maxVal}.`);
  }
  return num;
}

function parseFloatStrict(raw, name, minVal, maxVal) {
  if (raw === null || raw === undefined || String(raw).trim() === "") {
    throw new Error(`${name} is required.`);
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    throw new Error(`${name} must be a valid number.`);
  }
  if (num < minVal || num > maxVal) {
    throw new Error(`${name} must be between ${minVal} and ${maxVal}.`);
  }
  return Math.round(num * 10) / 10;
}

function scoreSingleRow(row) {
  const pidKey = String(row.product_id);
  const rateMap = BUNDLE.encoder.rate_map;
  const freqMap = BUNDLE.encoder.freq_map;
  const prodRate = Object.prototype.hasOwnProperty.call(rateMap, pidKey)
    ? rateMap[pidKey]
    : BUNDLE.encoder.global_mean;
  const prodFreq = Object.prototype.hasOwnProperty.call(freqMap, pidKey)
    ? freqMap[pidKey]
    : 0.0;

  const rawNum = [
    row.order_number,
    row.order_dow,
    row.order_hour_of_day,
    row.days_since_prior_order,
    row.add_to_cart_order,
    prodRate,
    prodFreq,
  ];

  const scaled = rawNum.map(
    (v, i) => (v - BUNDLE.scaler.mean[i]) / BUNDLE.scaler.scale[i]
  );
  const ohe = BUNDLE.departments.map((d) => (d === row.department ? 1.0 : 0.0));
  const feats = scaled.concat(ohe);

  let score = BUNDLE.hgb.baseline;
  const trees = BUNDLE.hgb.trees;
  for (let t = 0; t < trees.length; t++) {
    const nodes = trees[t];
    let idx = 0;
    while (true) {
      const node = nodes[idx];
      if (node[0] === 1) {
        score += node[5];
        break;
      }
      idx = feats[node[1]] <= node[2] ? node[3] : node[4];
    }
  }
  return 1.0 / (1.0 + Math.exp(-score));
}

function decisionRecommendation(prob) {
  if (prob >= 0.65) {
    return {
      tier: "high",
      action: "Show 1-Click Express Reorder Banner & Auto-Replenishment Reminder",
      detail:
        "Strong repeat-purchase signal. Feature this item at the top of the customer's 'Buy It Again' carousel or send a pre-checkout replenishment reminder.",
    };
  }
  if (prob >= 0.5) {
    return {
      tier: "moderate",
      action: "Include in Personalized Weekly Basket Nudge",
      detail:
        "Above the 50% decision threshold. Pair with a complementary staple or subtle cart reminder rather than a steep discount.",
    };
  }
  return {
    tier: "low",
    action: "Skip Reorder Reminder — Avoid Notification Fatigue",
    detail:
      "Below the 50% threshold. Treat as a one-off or exploratory item and allocate CRM impressions to higher-propensity staples.",
  };
}

function validateAndPredict() {
  const productIdRaw = toggleCustomEl.checked
    ? prodCustomEl.value
    : prodSelectEl.value;

  const row = {
    order_number: parseIntStrict(
      document.getElementById("order_number").value,
      "Customer Order Number (order_number)",
      2,
      100
    ),
    order_dow: parseIntStrict(
      document.getElementById("order_dow").value,
      "Order Day of Week (order_dow)",
      0,
      6
    ),
    order_hour_of_day: parseIntStrict(
      document.getElementById("order_hour_of_day").value,
      "Order Hour of Day (order_hour_of_day)",
      0,
      23
    ),
    days_since_prior_order: parseFloatStrict(
      document.getElementById("days_since_prior_order").value,
      "Days Since Prior Order",
      0,
      30
    ),
    add_to_cart_order: parseIntStrict(
      document.getElementById("add_to_cart_order").value,
      "Position Added to Cart (add_to_cart_order)",
      1,
      100
    ),
    product_id: parseIntStrict(
      productIdRaw,
      "Product Category ID (product_id)",
      1,
      999999
    ),
    department: String(deptEl.value || "").trim().toLowerCase(),
  };

  const warnings = [];
  const productMeta = PRODUCTS_BY_ID[row.product_id];
  if (!productMeta) {
    warnings.push(
      `Product ID ${row.product_id} was not in the 134-category training catalog; ProductStatsEncoder safely fell back to the global smoothed prior.`
    );
  } else if (productMeta.department !== row.department) {
    warnings.push(
      `Note: '${productMeta.product_name}' belongs to '${productMeta.department}', while '${row.department}' was evaluated.`
    );
  }

  const prob = scoreSingleRow(row);
  const daysCurve = [0, 3, 7, 10, 14, 21, 28, 30].map((d) => ({
    days: d,
    probability: scoreSingleRow({ ...row, days_since_prior_order: d }),
  }));
  const orderCurve = [2, 5, 10, 15, 25, 40, 60].map((o) => ({
    order_number: o,
    probability: scoreSingleRow({ ...row, order_number: o }),
  }));

  const overallRate = BUNDLE.model_info.dataset.overall_reorder_rate;
  return {
    probability: prob,
    prediction: prob >= 0.5 ? 1 : 0,
    recommendation: decisionRecommendation(prob),
    context: {
      product_name: productMeta
        ? productMeta.product_name
        : `Unseen Product #${row.product_id}`,
      department: row.department,
      department_reorder_rate: DEPT_STATS_MAP[row.department] ?? overallRate,
      product_train_reorder_rate: productMeta
        ? productMeta.train_reorder_rate
        : BUNDLE.model_info.dataset.train_reorder_rate,
      overall_reorder_rate: overallRate,
    },
    days_curve: daysCurve,
    order_curve: orderCurve,
    warnings,
  };
}

function renderPredictionCard(data) {
  const hero = document.getElementById("result-hero");
  const probPct = (data.probability * 100).toFixed(1);
  hero.classList.remove("tier-high", "tier-moderate", "tier-low");
  hero.classList.add(`tier-${data.recommendation.tier}`);

  document.getElementById("prob-value").textContent = `${probPct}%`;
  document.getElementById("progress-fill").style.width = `${Math.min(
    100,
    Math.max(0, data.probability * 100)
  )}%`;
  document.getElementById("pred-badge").textContent =
    data.prediction === 1 ? "Predict: Reorder (1)" : "Predict: No Reorder (0)";
  document.getElementById("decision-action").textContent = data.recommendation.action;
  document.getElementById("decision-detail").textContent = data.recommendation.detail;

  if (data.warnings.length > 0) {
    warningBanner.textContent = data.warnings.join(" ");
    warningBanner.style.display = "block";
  } else {
    warningBanner.style.display = "none";
  }
}

function renderBenchmarkChart(data) {
  const container = document.getElementById("benchmark-chart");
  const rows = [
    { label: "This Scenario (Model)", val: data.probability, color: "#0f6b4f" },
    {
      label: `Category (${data.context.product_name})`,
      val: data.context.product_train_reorder_rate,
      color: "#2563eb",
    },
    {
      label: `Dept (${data.context.department})`,
      val: data.context.department_reorder_rate,
      color: "#0891b2",
    },
    {
      label: "Store Avg Reorder Rate",
      val: data.context.overall_reorder_rate,
      color: "#64748b",
    },
  ];

  const W = 540,
    H = 165;
  const padL = 195,
    padR = 54,
    padT = 16,
    padB = 24;
  const chartW = W - padL - padR;
  const rowH = (H - padT - padB) / rows.length;
  const cutoffX = padL + 0.5 * chartW;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Benchmark probability comparison chart">`;
  [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
    const x = padL + tick * chartW;
    const isCutoff = tick === 0.5;
    svg += `<line x1="${x}" y1="${padT - 4}" x2="${x}" y2="${H - padB}" stroke="${
      isCutoff ? "#dc2626" : "#e2e8f0"
    }" stroke-width="${isCutoff ? "1.5" : "1"}" ${
      isCutoff ? 'stroke-dasharray="4 3"' : ""
    }/>`;
    svg += `<text x="${x}" y="${H - 6}" text-anchor="middle" font-size="10" fill="${
      isCutoff ? "#dc2626" : "#64748b"
    }" font-weight="${isCutoff ? "700" : "400"}">${Math.round(tick * 100)}%</text>`;
  });

  rows.forEach((r, idx) => {
    const y = padT + idx * rowH + 6;
    const barH = Math.max(14, rowH - 12);
    const bw = Math.max(2, r.val * chartW);
    const safeLabel = r.label.length > 26 ? r.label.slice(0, 25) + "…" : r.label;
    svg += `<text x="${padL - 8}" y="${
      y + barH / 2 + 4
    }" text-anchor="end" font-size="11.5" font-weight="${
      idx === 0 ? "700" : "500"
    }" fill="#14221c">${escapeHtml(safeLabel)}</text>`;
    svg += `<rect x="${padL}" y="${y}" width="${bw}" height="${barH}" rx="4" fill="${
      r.color
    }" opacity="${idx === 0 ? "1" : "0.82"}"/>`;
    svg += `<text x="${padL + bw + 6}" y="${
      y + barH / 2 + 4
    }" font-size="11" font-weight="700" fill="#14221c">${(r.val * 100).toFixed(
      1
    )}%</text>`;
  });
  svg += `<text x="${cutoffX}" y="10" text-anchor="middle" font-size="9.5" font-weight="700" fill="#dc2626">50% Cutoff</text>`;
  svg += `</svg>`;
  container.innerHTML = svg;
}

function renderSensitivityChart(data) {
  const container = document.getElementById("sensitivity-chart");
  const titleEl = document.getElementById("curve-title");
  const isDays = activeCurveMode === "days";
  const points = isDays ? data.days_curve : data.order_curve;
  const currentXVal = isDays
    ? Number(document.getElementById("days_since_prior_order").value)
    : Number(document.getElementById("order_number").value);

  titleEl.textContent = isDays
    ? "Live Sensitivity: Reorder Probability vs. Days Since Prior Order"
    : "Live Sensitivity: Reorder Probability vs. Customer Order Number";

  const W = 540,
    H = 195;
  const padL = 46,
    padR = 20,
    padT = 18,
    padB = 34;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;
  const minX = points[0][isDays ? "days" : "order_number"];
  const maxX = points[points.length - 1][isDays ? "days" : "order_number"];

  const xScale = (v) => padL + ((v - minX) / (maxX - minX || 1)) * chartW;
  const yScale = (p) => padT + (1 - p) * chartH;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Live sensitivity curve">`;
  [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
    const y = yScale(p);
    const isCut = p === 0.5;
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${
      isCut ? "#dc2626" : "#e2e8f0"
    }" stroke-width="${isCut ? "1.3" : "1"}" ${
      isCut ? 'stroke-dasharray="4 3"' : ""
    }/>`;
    svg += `<text x="${padL - 6}" y="${
      y + 3
    }" text-anchor="end" font-size="10" fill="${
      isCut ? "#dc2626" : "#64748b"
    }">${Math.round(p * 100)}%</text>`;
  });

  const coords = points.map((pt) => {
    const xv = pt[isDays ? "days" : "order_number"];
    return [xScale(xv), yScale(pt.probability), xv, pt.probability];
  });
  const pathD = coords
    .map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`)
    .join(" ");
  svg += `<path d="${pathD}" fill="none" stroke="#0f6b4f" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>`;

  coords.forEach((c) => {
    svg += `<circle cx="${c[0]}" cy="${c[1]}" r="3.6" fill="#0f6b4f"/>`;
    svg += `<text x="${c[0]}" y="${
      H - 12
    }" text-anchor="middle" font-size="10" fill="#52635b">${c[2]}${
      isDays ? "d" : ""
    }</text>`;
  });

  if (Number.isFinite(currentXVal)) {
    const clampedX = Math.min(maxX, Math.max(minX, currentXVal));
    const cx = xScale(clampedX);
    const cy = yScale(data.probability);
    svg += `<circle cx="${cx}" cy="${cy}" r="6" fill="#ffffff" stroke="#b45309" stroke-width="3"/>`;
    const labelX = Math.min(W - padR - 46, Math.max(padL + 46, cx));
    const labelY = cy < padT + 28 ? cy + 18 : cy - 12;
    svg += `<text x="${labelX}" y="${labelY}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b45309" stroke="#ffffff" stroke-width="3" paint-order="stroke">Current (${(
      data.probability * 100
    ).toFixed(1)}%)</text>`;
  }

  svg += `</svg>`;
  container.innerHTML = svg;
}

function populateProductsForDepartment(dept, preferredProductId = null) {
  const products = BUNDLE.model_info.products;
  const filtered = products.filter((p) => p.department === dept);
  const list = filtered.length > 0 ? filtered : products;
  prodSelectEl.innerHTML = "";
  list.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = String(p.product_id);
    opt.textContent = `${p.product_name} (ID ${p.product_id} · ${(
      p.train_reorder_rate * 100
    ).toFixed(1)}% hist. reorder)`;
    prodSelectEl.appendChild(opt);
  });
  if (preferredProductId && list.some((p) => p.product_id === Number(preferredProductId))) {
    prodSelectEl.value = String(preferredProductId);
  }
}

function renderStaticSections() {
  const info = BUNDLE.model_info;
  const te = info.test_evaluation;
  const ds = info.dataset;

  document.getElementById("kpi-auc").textContent = te.test_roc_auc.toFixed(4);
  document.getElementById("kpi-auc-sub").textContent = `+${te.gain_vs_dummy_roc_auc.toFixed(
    4
  )} over Dummy (${te.dummy_test_roc_auc.toFixed(4)})`;
  document.getElementById("kpi-target").textContent =
    te.meets_0_72_criterion && te.meets_plus_0_18_criterion ? "PASSED" : "CHECK";
  document.getElementById("kpi-f1").textContent = te.test_f1.toFixed(4);
  document.getElementById("kpi-f1-sub").textContent = `Recall: ${(
    te.test_recall * 100
  ).toFixed(1)}% · Precision: ${(te.test_precision * 100).toFixed(1)}%`;
  document.getElementById("kpi-model").textContent = te.winning_model;
  document.getElementById(
    "kpi-params"
  ).textContent = `lr=${te.best_params.learning_rate}, depth=${te.best_params.max_depth}, iter=${te.best_params.max_iter}`;

  const cvBody = document.getElementById("cv-table-body");
  cvBody.innerHTML = info.cv_comparison
    .map(
      (r) => `
      <tr class="${r.model === te.winning_model ? "winner-row" : ""}">
        <td>${escapeHtml(r.model)}</td>
        <td>${r.cv_roc_auc.toFixed(4)}</td>
        <td>${r.cv_roc_auc_std.toFixed(4)}</td>
        <td>+${r.gain_vs_dummy.toFixed(4)}</td>
        <td>${r.cv_f1 !== null ? r.cv_f1.toFixed(4) : "—"}</td>
        <td>${
          r.cv_roc_auc >= 0.72
            ? '<span class="pill-pass">Yes</span>'
            : '<span class="pill-base">Baseline</span>'
        }</td>
      </tr>`
    )
    .join("");

  const maxImp =
    info.feature_importance[0].roc_auc_drop > 0
      ? info.feature_importance[0].roc_auc_drop
      : 0.15;
  document.getElementById("imp-list").innerHTML = info.feature_importance
    .map((item) => {
      const pct = item.roc_auc_drop > 0 ? (item.roc_auc_drop / maxImp) * 100 : 0;
      const sign = item.roc_auc_drop >= 0 ? "+" : "";
      return `
        <div class="imp-row">
          <code>${escapeHtml(item.feature)}</code>
          <div class="imp-track"><div class="imp-bar" style="width:${pct.toFixed(1)}%"></div></div>
          <span style="text-align:right;font-weight:600;">${sign}${item.roc_auc_drop.toFixed(4)}</span>
        </div>`;
    })
    .join("");

  document.getElementById("fairness-gap").textContent = `${(
    info.fairness_audit_test.max_tpr_gap * 100
  ).toFixed(2)} pp`;
  document.getElementById("fairness-table-body").innerHTML =
    info.fairness_audit_test.top_5_departments
      .map(
        (r) => `
      <tr>
        <td>${escapeHtml(titleCase(r.department))}</td>
        <td>${r.test_sample_size.toLocaleString()}</td>
        <td>${(r.actual_reorder_rate * 100).toFixed(1)}%</td>
        <td><strong>${(r.equal_opportunity_tpr * 100).toFixed(1)}%</strong></td>
      </tr>`
      )
      .join("");

  document.getElementById("data-source-li").innerHTML = `
    <strong>Dataset &amp; Licence:</strong>
    <a href="${escapeHtml(ds.source_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(
    ds.title
  )}</a>
    (Kaggle public release, academic/student research use permitted). Raw file has
    ${ds.raw_rows.toLocaleString()} rows; after removing ${ds.first_order_rows_removed.toLocaleString()}
    structural first-order rows (<code>order_number == 1</code>), ${ds.sampled_users.toLocaleString()} users
    (${ds.working_rows.toLocaleString()} rows, ${(ds.overall_reorder_rate * 100).toFixed(2)}% positive reorder rate)
    were split 80/20 by <code>user_id</code> into ${ds.train_rows.toLocaleString()} training rows
    and ${ds.test_rows.toLocaleString()} unseen test rows.`;

  document.getElementById("limits-li").innerHTML = `
    <strong>Key Model Limitations:</strong>
    (1) Valid only for <em>returning orders</em> (<code>order_number &ge; 2</code>);
    (2) Reflects 2017 US online grocery habits rather than non-grocery retail or seasonal promotions;
    (3) Unseen <code>product_id</code> inputs fall back to the global training reorder prior (${(
      ds.train_reorder_rate * 100
    ).toFixed(2)}%);
    (4) At a uniform 0.50 threshold, lower-base-rate categories like <em>Frozen</em> (${(
      info.fairness_audit_test.top_5_departments[4].equal_opportunity_tpr * 100
    ).toFixed(1)}% TPR) receive fewer reminders than daily staples like <em>Dairy &amp; Eggs</em> (${(
      info.fairness_audit_test.top_5_departments[1].equal_opportunity_tpr * 100
    ).toFixed(1)}% TPR)—teams should rank top-K items per shopper or calibrate category thresholds.`;

  document.getElementById("footer-meta").innerHTML = `
    <strong>ICT336 Machine Learning (Section 130) · Group Pey Gourn:</strong>
    ${info.project.team.map(escapeHtml).join(" · ")} ·
    Trained with scikit-learn ${escapeHtml(info.project.sklearn_version)} (<code>random_state=${
    info.project.random_state
  }</code>).`;
}

function runPrediction() {
  errorBanner.textContent = "";
  errorBanner.style.display = "none";
  try {
    const data = validateAndPredict();
    lastPredictionData = data;
    renderPredictionCard(data);
    renderBenchmarkChart(data);
    renderSensitivityChart(data);
  } catch (err) {
    errorBanner.textContent = err.message || "Invalid input values.";
    errorBanner.style.display = "block";
  }
}

async function init() {
  const res = await fetch("assets/model_web.json");
  if (!res.ok) {
    throw new Error("Could not load assets/model_web.json");
  }
  BUNDLE = await res.json();

  BUNDLE.model_info.products.forEach((p) => {
    PRODUCTS_BY_ID[p.product_id] = p;
  });
  BUNDLE.model_info.department_stats.forEach((d) => {
    DEPT_STATS_MAP[d.department] = d.reorder_rate;
  });

  // Populate departments
  const sortedDepts = [...BUNDLE.departments].sort();
  deptEl.innerHTML = sortedDepts
    .map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(titleCase(d))}</option>`)
    .join("");

  // Populate hours 0-23
  const hourEl = document.getElementById("order_hour_of_day");
  hourEl.innerHTML = Array.from({ length: 24 }, (_, h) => {
    const hh = String(h).padStart(2, "0");
    return `<option value="${h}" ${h === 9 ? "selected" : ""}>${hh}:00 (Hour ${h})</option>`;
  }).join("");

  deptEl.addEventListener("change", () => {
    populateProductsForDepartment(deptEl.value);
  });

  toggleCustomEl.addEventListener("change", () => {
    const custom = toggleCustomEl.checked;
    catalogWrap.style.display = custom ? "none" : "flex";
    customWrap.style.display = custom ? "flex" : "none";
  });

  document.querySelectorAll(".btn-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll(".btn-preset")
        .forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      toggleCustomEl.checked = false;
      catalogWrap.style.display = "flex";
      customWrap.style.display = "none";
      deptEl.value = p.department;
      populateProductsForDepartment(p.department, p.product_id);
      document.getElementById("order_number").value = p.order_number;
      document.getElementById("days_since_prior_order").value = p.days_since_prior_order;
      document.getElementById("add_to_cart_order").value = p.add_to_cart_order;
      document.getElementById("order_dow").value = String(p.order_dow);
      hourEl.value = String(p.order_hour_of_day);
      runPrediction();
    });
  });

  document.querySelectorAll(".chart-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document
        .querySelectorAll(".chart-tab")
        .forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      activeCurveMode = tab.dataset.curve;
      if (lastPredictionData) {
        renderSensitivityChart(lastPredictionData);
      }
    });
  });

  formEl.addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  renderStaticSections();
  deptEl.value = PRESETS.staple.department;
  populateProductsForDepartment(PRESETS.staple.department, PRESETS.staple.product_id);
  runPrediction();
}

init().catch((err) => {
  errorBanner.textContent = `Initialization error: ${err.message}`;
  errorBanner.style.display = "block";
});
