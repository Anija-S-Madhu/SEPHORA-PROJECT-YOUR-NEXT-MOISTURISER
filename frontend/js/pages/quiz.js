/**
 * Guided Multi-Step Skin Profile & Recommendation Wizard
 * Submits real inputs to POST /api/recommendations.
 */

import { api } from "../api.js";
import { state, showToast } from "../state.js";
import { escapeHtml, formatINR, renderLoading, renderErrorState } from "../components.js";

const SKIN_OPTIONS = [
  { key: "Dry", desc: "Often feels tight, flaky, or thirsty for extra moisture." },
  { key: "Oily", desc: "Prone to midday shine and prefers lightweight, breathable textures." },
  { key: "Combination", desc: "Balanced or dry cheeks paired with a shinier T-zone." },
  { key: "Normal", desc: "Generally comfortable and balanced across most areas." },
];

const COMMON_AVOID_OPTIONS = [
  "Fragrance",
  "Alcohol",
  "Dimethicone",
  "Silicones",
  "Parabens",
  "Sulfates",
  "Phenoxyethanol",
  "Essential Oils",
];

let wizardFilters = null;
let catalogCache = [];

export async function renderQuizPage(container) {
  container.innerHTML = renderLoading("Preparing your skincare studio...", "Loading actual ingredients and budget bounds from our dataset.");

  try {
    const [filtersData, prodData] = await Promise.all([
      api.getFilters(),
      catalogCache.length > 0 ? Promise.resolve({ products: catalogCache }) : api.getProducts({ page: 1, per_page: 100, sort_by: "review_count" }),
    ]);
    wizardFilters = filtersData;
    if (prodData.products) {
      catalogCache = prodData.products;
    }

    // Hydrate liked_product_objects when preferences were loaded from SQLite session
    const likedIds = state.preferences.liked_products || [];
    if (likedIds.length > 0 && state.preferences.liked_product_objects.length < likedIds.length) {
      const resolved = [];
      for (const pid of likedIds) {
        let found = catalogCache.find((p) => p.product_id === pid);
        if (!found) {
          try {
            const detail = await api.getProductById(pid);
            if (detail && detail.product) {
              found = detail.product;
              catalogCache.push(found);
            }
          } catch {
            // Skip if product ID unavailable
          }
        }
        if (found) resolved.push(found);
      }
      state.preferences.liked_product_objects = resolved;
    }
  } catch (err) {
    container.innerHTML = renderErrorState(err.message, "retry-quiz-load");
    const retryBtn = document.getElementById("retry-quiz-load");
    if (retryBtn) retryBtn.addEventListener("click", () => renderQuizPage(container));
    return;
  }

  renderStep(container);
}

function renderStep(container) {
  const step = state.quizStep;
  const prefs = state.preferences;
  const totalSteps = 6;
  const pct = Math.round((step / totalSteps) * 100);
  const budgetMeta = wizardFilters.budget_inr || { min: 679, max: 34000 };

  let stepBody = "";

  if (step === 1) {
    stepBody = `
      <span class="eyebrow">Step 1 of 5 · Skin Profile</span>
      <h2>What's your skin type?</h2>
      <p>Select the skin type that best describes how your skin usually feels.</p>
      <div class="skin-cards-grid" role="radiogroup" aria-label="Skin type options">
        ${SKIN_OPTIONS.map((opt) => {
          const selected = prefs.skin_type.toLowerCase() === opt.key.toLowerCase();
          return `
            <button
              type="button"
              class="selectable-card ${selected ? "selected" : ""}"
              data-skin="${opt.key}"
              role="radio"
              aria-checked="${selected}"
            >
              <h4>${opt.key}</h4>
              <p>${opt.desc}</p>
            </button>
          `;
        }).join("")}
      </div>
      <div class="field-error" id="wizard-step-err"></div>
    `;
  } else if (step === 2) {
    stepBody = `
      <span class="eyebrow">Step 2 of 5 · Budget</span>
      <h2>What's your comfortable budget?</h2>
      <p>Filter moisturisers within your estimated INR range (${formatINR(budgetMeta.min)} – ${formatINR(budgetMeta.max)}).</p>

      <div class="budget-presets" aria-label="Quick budget presets">
        <button type="button" class="chip-btn" data-bmin="500" data-bmax="2500">Under ₹2,500</button>
        <button type="button" class="chip-btn" data-bmin="2000" data-bmax="5000">₹2,000 – ₹5,000</button>
        <button type="button" class="chip-btn" data-bmin="5000" data-bmax="10000">₹5,000 – ₹10,000</button>
        <button type="button" class="chip-btn" data-bmin="500" data-bmax="34000">All Prices</button>
      </div>

      <div class="budget-grid">
        <div class="form-group">
          <label class="form-label" for="min-budget-input">Minimum Budget (INR)</label>
          <input class="form-control" id="min-budget-input" type="number" min="0" max="50000" step="100" value="${prefs.min_budget ?? ""}" />
        </div>
        <div class="form-group">
          <label class="form-label" for="max-budget-input">Maximum Budget (INR)</label>
          <input class="form-control" id="max-budget-input" type="number" min="0" max="50000" step="100" value="${prefs.max_budget ?? ""}" />
        </div>
      </div>
      <div class="notice-banner" role="note">
        <strong>Price Note:</strong> ${escapeHtml(budgetMeta.price_note || "INR prices are estimated conversions from the original USD dataset and may differ from actual Indian retail prices.")}
      </div>
      <div class="field-error" id="wizard-step-err"></div>
    `;
  } else if (step === 3) {
    const ingOptions = (wizardFilters.top_ingredients || []).map((i) => i.ingredient_name);
    const extras = ["Hyaluronic Acid", "Niacinamide", "Ceramides", "Squalane", "Retinol", "Salicylic Acid", "Vitamin C"];
    const merged = Array.from(new Set([...extras, ...ingOptions]));

    stepBody = `
      <span class="eyebrow">Step 3 of 5 · Preferred Ingredients</span>
      <h2>Choose ingredients your skin loves</h2>
      <p>Search and select one or more ingredients from our dataset (optional).</p>
      <div class="form-group">
        <label class="form-label" for="pref-ing-search">Search ingredients</label>
        <input class="form-control" id="pref-ing-search" type="search" placeholder="Search e.g. Hyaluronic Acid, Niacinamide, Squalane..." />
      </div>
      <div class="selected-chips-bar" id="pref-selected-bar"></div>
      <div class="chips-selector-grid" id="pref-chips-grid">
        ${merged
          .map((name) => {
            const active = prefs.preferred_ingredients.some((x) => x.toLowerCase() === name.toLowerCase());
            return `<button type="button" class="chip-btn ${active ? "active" : ""}" data-pref-ing="${escapeHtml(name)}">${escapeHtml(name)}</button>`;
          })
          .join("")}
      </div>
    `;
  } else if (step === 4) {
    const ingOptions = (wizardFilters.top_ingredients || []).map((i) => i.ingredient_name);
    const mergedAvoid = Array.from(new Set([...COMMON_AVOID_OPTIONS, ...ingOptions.slice(0, 25)]));

    stepBody = `
      <span class="eyebrow">Step 4 of 5 · Ingredients to Avoid</span>
      <h2>Anything you prefer to skip?</h2>
      <p>Products containing your avoided ingredients will be excluded from results (optional).</p>
      <div class="notice-banner" role="note">
        <strong>Transparency Notice:</strong> Products with missing ingredient information in the dataset cannot be guaranteed free of an avoided ingredient and will also be excluded when filters are active.
      </div>
      <div class="form-group">
        <label class="form-label" for="avoid-ing-search">Search or type an ingredient to avoid</label>
        <div style="display:flex;gap:0.5rem;">
          <input class="form-control" id="avoid-ing-search" type="search" placeholder="e.g. Fragrance, Parabens, Dimethicone..." />
          <button type="button" class="btn btn-outline btn-sm" id="add-custom-avoid-btn">Add</button>
        </div>
      </div>
      <div class="selected-chips-bar" id="avoid-selected-bar"></div>
      <div class="chips-selector-grid" id="avoid-chips-grid">
        ${mergedAvoid
          .map((name) => {
            const active = prefs.avoid_ingredients.some((x) => x.toLowerCase() === name.toLowerCase());
            return `<button type="button" class="chip-btn ${active ? "active" : ""}" data-avoid-ing="${escapeHtml(name)}">${escapeHtml(name)}</button>`;
          })
          .join("")}
      </div>
    `;
  } else if (step === 5) {
    stepBody = `
      <span class="eyebrow">Step 5 of 5 · Previously Liked Moisturisers</span>
      <h2>Have you loved any moisturisers before?</h2>
      <p>Optional: select moisturisers you already enjoy so our existing-user model can find similar formulas, or skip for our new-user skin-aware recommendations.</p>
      <div class="form-group">
        <label class="form-label" for="liked-prod-search">Search moisturisers by name or brand</label>
        <input class="form-control" id="liked-prod-search" type="search" placeholder="Search e.g. Ultra Repair Cream, Aqua Bomb, Clinique..." />
      </div>
      <div class="selected-chips-bar" id="liked-selected-bar"></div>
      <div class="chips-selector-grid" id="liked-prod-list" style="max-height:260px;"></div>
    `;
  } else {
    stepBody = `
      <span class="eyebrow">Summary · Ready to Match</span>
      <h2>Your Skincare Preferences</h2>
      <p>Review your choices before submitting to the SEPHORA hybrid recommendation engine.</p>
      <div class="cards-grid-2" style="margin:1.25rem 0;">
        <div class="metric-box">
          <span>Skin Type</span>
          <strong>${escapeHtml(prefs.skin_type || "Not specified")}</strong>
        </div>
        <div class="metric-box">
          <span>Budget Range (Estimated INR)</span>
          <strong>${formatINR(prefs.min_budget)} – ${formatINR(prefs.max_budget)}</strong>
        </div>
        <div class="metric-box">
          <span>Preferred Ingredients (${prefs.preferred_ingredients.length})</span>
          <strong>${prefs.preferred_ingredients.length ? escapeHtml(prefs.preferred_ingredients.join(", ")) : "None selected"}</strong>
        </div>
        <div class="metric-box">
          <span>Avoid Ingredients (${prefs.avoid_ingredients.length})</span>
          <strong>${prefs.avoid_ingredients.length ? escapeHtml(prefs.avoid_ingredients.join(", ")) : "None selected"}</strong>
        </div>
      </div>
      <div class="metric-box" style="margin-bottom:1.25rem;">
        <span>Recommendation Workflow & Previously Liked Products (${prefs.liked_products.length})</span>
        <strong>${
          prefs.liked_products.length > 0
            ? `Existing-User Validation-Tuned Hybrid (${escapeHtml(prefs.liked_product_objects.map((p) => p.product_name).join(", "))})`
            : "New-User Skin-Aware Hybrid (no previous product history)"
        }</strong>
      </div>
      <div class="field-error" id="wizard-submit-err"></div>
    `;
  }

  container.innerHTML = `
    <div class="wizard-container">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;">
        <strong style="font-family:var(--font-serif);font-size:1.3rem;">SEPHORA Skin Profile</strong>
        <button type="button" class="btn btn-ghost btn-sm" id="wizard-reset-btn">Reset</button>
      </div>
      <div class="wizard-progress-bar" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100">
        <div class="wizard-progress-fill" style="width:${pct}%"></div>
      </div>
      <div class="wizard-step-meta">
        <span>Step ${step} of ${totalSteps}</span>
        <span>${pct}% complete</span>
      </div>

      ${stepBody}

      <div class="wizard-nav">
        <button type="button" class="btn btn-outline" id="wizard-prev-btn" ${step === 1 ? "disabled" : ""}>Back</button>
        <div style="display:flex;gap:0.65rem;">
          ${step >= 3 && step <= 5 ? `<button type="button" class="btn btn-ghost" id="wizard-skip-btn">Skip Step</button>` : ""}
          ${
            step < totalSteps
              ? `<button type="button" class="btn btn-primary" id="wizard-next-btn">Continue</button>`
              : `<button type="button" class="btn btn-primary" id="wizard-submit-btn">Find My Match</button>`
          }
        </div>
      </div>
    </div>
  `;

  bindStepHandlers(container, step);
}

function bindStepHandlers(container, step) {
  const prefs = state.preferences;

  document.getElementById("wizard-reset-btn")?.addEventListener("click", () => {
    state.quizStep = 1;
    state.preferences = {
      skin_type: "",
      min_budget: 500,
      max_budget: 6000,
      preferred_ingredients: [],
      avoid_ingredients: [],
      liked_products: [],
      liked_product_objects: [],
      limit: 12,
    };
    renderStep(container);
  });

  if (step === 1) {
    container.querySelectorAll("[data-skin]").forEach((btn) => {
      btn.addEventListener("click", () => {
        prefs.skin_type = btn.getAttribute("data-skin");
        renderStep(container);
      });
    });
  }

  if (step === 2) {
    container.querySelectorAll("[data-bmin]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const bmin = Number(btn.getAttribute("data-bmin"));
        const bmax = Number(btn.getAttribute("data-bmax"));
        prefs.min_budget = bmin;
        prefs.max_budget = bmax;
        document.getElementById("min-budget-input").value = bmin;
        document.getElementById("max-budget-input").value = bmax;
      });
    });
  }

  if (step === 3) {
    const renderPrefSelected = () => {
      const bar = document.getElementById("pref-selected-bar");
      bar.innerHTML = prefs.preferred_ingredients
        .map(
          (name) => `
          <span class="selected-chip">${escapeHtml(name)} <button type="button" data-rm-pref="${escapeHtml(name)}" aria-label="Remove ${escapeHtml(name)}">×</button></span>
        `
        )
        .join("");
      bar.querySelectorAll("[data-rm-pref]").forEach((b) => {
        b.addEventListener("click", () => {
          const val = b.getAttribute("data-rm-pref");
          prefs.preferred_ingredients = prefs.preferred_ingredients.filter((x) => x !== val);
          renderStep(container);
        });
      });
    };
    renderPrefSelected();

    container.querySelectorAll("[data-pref-ing]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.getAttribute("data-pref-ing");
        const exists = prefs.preferred_ingredients.some((x) => x.toLowerCase() === val.toLowerCase());
        if (exists) {
          prefs.preferred_ingredients = prefs.preferred_ingredients.filter((x) => x.toLowerCase() !== val.toLowerCase());
        } else {
          prefs.preferred_ingredients.push(val);
        }
        btn.classList.toggle("active", !exists);
        renderPrefSelected();
      });
    });

    document.getElementById("pref-ing-search")?.addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase();
      container.querySelectorAll("[data-pref-ing]").forEach((btn) => {
        const text = btn.getAttribute("data-pref-ing").toLowerCase();
        btn.style.display = text.includes(q) ? "" : "none";
      });
    });
  }

  if (step === 4) {
    const renderAvoidSelected = () => {
      const bar = document.getElementById("avoid-selected-bar");
      bar.innerHTML = prefs.avoid_ingredients
        .map(
          (name) => `
          <span class="selected-chip">${escapeHtml(name)} <button type="button" data-rm-avoid="${escapeHtml(name)}" aria-label="Remove ${escapeHtml(name)}">×</button></span>
        `
        )
        .join("");
      bar.querySelectorAll("[data-rm-avoid]").forEach((b) => {
        b.addEventListener("click", () => {
          const val = b.getAttribute("data-rm-avoid");
          prefs.avoid_ingredients = prefs.avoid_ingredients.filter((x) => x !== val);
          renderStep(container);
        });
      });
    };
    renderAvoidSelected();

    container.querySelectorAll("[data-avoid-ing]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.getAttribute("data-avoid-ing");
        const exists = prefs.avoid_ingredients.some((x) => x.toLowerCase() === val.toLowerCase());
        if (exists) {
          prefs.avoid_ingredients = prefs.avoid_ingredients.filter((x) => x.toLowerCase() !== val.toLowerCase());
        } else {
          prefs.avoid_ingredients.push(val);
        }
        btn.classList.toggle("active", !exists);
        renderAvoidSelected();
      });
    });

    const searchInput = document.getElementById("avoid-ing-search");
    searchInput?.addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase();
      container.querySelectorAll("[data-avoid-ing]").forEach((btn) => {
        btn.style.display = btn.getAttribute("data-avoid-ing").toLowerCase().includes(q) ? "" : "none";
      });
    });

    document.getElementById("add-custom-avoid-btn")?.addEventListener("click", () => {
      const val = searchInput?.value.trim();
      if (!val) return;
      if (!prefs.avoid_ingredients.some((x) => x.toLowerCase() === val.toLowerCase())) {
        prefs.avoid_ingredients.push(val);
        searchInput.value = "";
        renderStep(container);
      }
    });
  }

  if (step === 5) {
    const renderLikedList = (query = "") => {
      const bar = document.getElementById("liked-selected-bar");
      bar.innerHTML = prefs.liked_product_objects
        .map(
          (p) => `
          <span class="selected-chip">${escapeHtml(p.brand_name)} — ${escapeHtml(p.product_name)} <button type="button" data-rm-liked="${escapeHtml(p.product_id)}">×</button></span>
        `
        )
        .join("");
      bar.querySelectorAll("[data-rm-liked]").forEach((b) => {
        b.addEventListener("click", () => {
          const pid = b.getAttribute("data-rm-liked");
          prefs.liked_products = prefs.liked_products.filter((id) => id !== pid);
          prefs.liked_product_objects = prefs.liked_product_objects.filter((p) => p.product_id !== pid);
          renderLikedList(document.getElementById("liked-prod-search")?.value || "");
        });
      });

      const listEl = document.getElementById("liked-prod-list");
      const q = query.trim().toLowerCase();
      const filtered = catalogCache
        .filter((p) => !q || p.product_name.toLowerCase().includes(q) || p.brand_name.toLowerCase().includes(q))
        .slice(0, 36);

      listEl.innerHTML = filtered
        .map((p) => {
          const active = prefs.liked_products.includes(p.product_id);
          return `<button type="button" class="chip-btn ${active ? "active" : ""}" data-pick-liked="${escapeHtml(p.product_id)}">${escapeHtml(p.brand_name)} · ${escapeHtml(p.product_name)}</button>`;
        })
        .join("");

      listEl.querySelectorAll("[data-pick-liked]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pid = btn.getAttribute("data-pick-liked");
          const prod = catalogCache.find((x) => x.product_id === pid);
          if (!prod) return;
          if (prefs.liked_products.includes(pid)) {
            prefs.liked_products = prefs.liked_products.filter((id) => id !== pid);
            prefs.liked_product_objects = prefs.liked_product_objects.filter((x) => x.product_id !== pid);
          } else {
            prefs.liked_products.push(pid);
            prefs.liked_product_objects.push(prod);
          }
          renderLikedList(document.getElementById("liked-prod-search")?.value || "");
        });
      });
    };

    renderLikedList();

    let debounceTimer = null;
    document.getElementById("liked-prod-search")?.addEventListener("input", (e) => {
      const q = e.target.value;
      window.clearTimeout(debounceTimer);
      debounceTimer = window.setTimeout(async () => {
        if (q.trim().length >= 2) {
          try {
            const res = await api.getProducts({ search: q.trim(), per_page: 30 });
            res.products.forEach((p) => {
              if (!catalogCache.some((c) => c.product_id === p.product_id)) {
                catalogCache.push(p);
              }
            });
          } catch {
            // Fall back to local cache silently
          }
        }
        renderLikedList(q);
      }, 220);
    });
  }

  document.getElementById("wizard-prev-btn")?.addEventListener("click", () => {
    if (state.quizStep > 1) {
      state.quizStep -= 1;
      renderStep(container);
    }
  });

  document.getElementById("wizard-skip-btn")?.addEventListener("click", () => {
    state.quizStep += 1;
    renderStep(container);
  });

  document.getElementById("wizard-next-btn")?.addEventListener("click", () => {
    const errEl = document.getElementById("wizard-step-err");
    if (errEl) errEl.textContent = "";

    if (step === 1 && !prefs.skin_type) {
      errEl.textContent = "Please select your skin type to continue.";
      return;
    }
    if (step === 2) {
      const minVal = document.getElementById("min-budget-input").value;
      const maxVal = document.getElementById("max-budget-input").value;
      const minNum = minVal === "" ? null : Number(minVal);
      const maxNum = maxVal === "" ? null : Number(maxVal);
      if ((minNum !== null && minNum < 0) || (maxNum !== null && maxNum < 0)) {
        errEl.textContent = "Budget values must be 0 or greater.";
        return;
      }
      if (minNum !== null && maxNum !== null && minNum > maxNum) {
        errEl.textContent = "Minimum budget cannot exceed maximum budget.";
        return;
      }
      prefs.min_budget = minNum;
      prefs.max_budget = maxNum;
    }

    state.quizStep += 1;
    renderStep(container);
  });

  document.getElementById("wizard-submit-btn")?.addEventListener("click", async () => {
    const errEl = document.getElementById("wizard-submit-err");
    errEl.textContent = "";
    const payload = {
      skin_type: prefs.skin_type || null,
      min_budget: prefs.min_budget,
      max_budget: prefs.max_budget,
      preferred_ingredients: prefs.preferred_ingredients,
      avoid_ingredients: prefs.avoid_ingredients,
      liked_products: prefs.liked_products,
      limit: prefs.limit || 12,
    };

    container.innerHTML = renderLoading(
      "Your skincare matches are being curated...",
      "Running the SEPHORA hybrid recommendation engine."
    );

    try {
      const response = await api.getRecommendations(payload);
      state.lastRecommendationPayload = payload;
      state.recommendationResult = response;
      window.location.hash = "#/results";
    } catch (err) {
      showToast(err.message);
      renderStep(container);
      const afterErr = document.getElementById("wizard-submit-err");
      if (afterErr) afterErr.textContent = err.message;
    }
  });
}
