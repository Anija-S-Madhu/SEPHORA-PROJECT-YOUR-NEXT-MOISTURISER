/**
 * Recommendation Results page (#/results) and Explore Products Catalog page (#/discover).
 */

import { api } from "../api.js";
import { state } from "../state.js";
import {
  attachProductCardHandlers,
  escapeHtml,
  formatINR,
  renderEmptyState,
  renderErrorState,
  renderLoading,
  renderProductCard,
} from "../components.js";

export async function renderResultsPage(container) {
  let result = state.recommendationResult;

  if (!result && state.lastRecommendationPayload) {
    container.innerHTML = renderLoading();
    try {
      result = await api.getRecommendations(state.lastRecommendationPayload);
      state.recommendationResult = result;
    } catch (err) {
      container.innerHTML = renderErrorState(err.message);
      return;
    }
  }

  if (!result) {
    container.innerHTML = `
      <div class="container section">
        ${renderEmptyState(
          "No active recommendation session yet",
          "Tell us about your skin type, budget, and ingredient preferences so we can generate personalised moisturiser matches.",
          "#/quiz",
          "Start Skin Profile"
        )}
      </div>
    `;
    return;
  }

  let currentSort = "score";

  const draw = () => {
    const items = [...(result.recommendations || [])];
    if (currentSort === "price_asc") items.sort((a, b) => a.price_inr - b.price_inr);
    else if (currentSort === "price_desc") items.sort((a, b) => b.price_inr - a.price_inr);
    else if (currentSort === "rating") items.sort((a, b) => (b.avg_review_rating ?? -1) - (a.avg_review_rating ?? -1));
    else items.sort((a, b) => (b.recommendation_score ?? 0) - (a.recommendation_score ?? 0));

    const prodMap = new Map(items.map((p) => [p.product_id, p]));
    const budgetText =
      result.budget_filter_inr?.min !== null || result.budget_filter_inr?.max !== null
        ? `${result.budget_filter_inr?.min !== null ? formatINR(result.budget_filter_inr.min) : "Any"} – ${result.budget_filter_inr?.max !== null ? formatINR(result.budget_filter_inr.max) : "Any"}`
        : "Any budget";

    container.innerHTML = `
      <div class="container" style="padding-bottom:3rem;">
        <div class="results-header-card">
          <span class="eyebrow">Personalised Results · ${result.user_type === "existing" ? "Existing-User Hybrid" : "New-User Skin-Aware Hybrid"}</span>
          <h1>Your Skincare Matches.</h1>
          <p>
            Showing <strong>${items.length}</strong> moisturisers out of <strong>${result.total_eligible_candidates ?? items.length}</strong> eligible matches for
            <strong>${escapeHtml(result.skin_type || "All Skin Types")}</strong> skin within <strong>${escapeHtml(budgetText)}</strong>.
          </p>

          <div class="tag-list">
            ${result.skin_type ? `<span class="tag-pill match">Skin: ${escapeHtml(result.skin_type)}</span>` : ""}
            <span class="tag-pill">Budget: ${escapeHtml(budgetText)}</span>
            ${(result.preferred_ingredients || []).map((i) => `<span class="tag-pill match">Love: ${escapeHtml(i)}</span>`).join("")}
            ${(result.avoid_ingredients || []).map((i) => `<span class="tag-pill">Avoid: ${escapeHtml(i)}</span>`).join("")}
          </div>

          ${
            result.excluded_unknown_ingredients_count > 0
              ? `<p style="font-size:0.8rem;margin-top:0.65rem;margin-bottom:0;">Note: ${result.excluded_unknown_ingredients_count} product(s) missing ingredient records were excluded because avoided ingredients were specified.</p>`
              : ""
          }

          <div class="toolbar-row">
            <span style="font-size:0.82rem;color:var(--cocoa-55);">${escapeHtml(result.price_note || "")}</span>
            <div class="filter-controls-bar">
              <label for="results-sort-select" style="font-size:0.86rem;font-weight:600;">Sort by:</label>
              <select id="results-sort-select" class="form-control" style="width:auto;padding:0.45rem 0.85rem;">
                <option value="score" ${currentSort === "score" ? "selected" : ""}>Best Match Score</option>
                <option value="rating" ${currentSort === "rating" ? "selected" : ""}>Highest Rating</option>
                <option value="price_asc" ${currentSort === "price_asc" ? "selected" : ""}>Price: Low to High</option>
                <option value="price_desc" ${currentSort === "price_desc" ? "selected" : ""}>Price: High to Low</option>
              </select>
              <a href="#/quiz" class="btn btn-outline btn-sm">Refine Preferences</a>
            </div>
          </div>
        </div>

        ${
          items.length === 0
            ? renderEmptyState(
                "No moisturisers matched all selected filters",
                "Try widening your INR budget or removing one of your avoided-ingredient filters.",
                "#/quiz",
                "Update Preferences"
              )
            : `<div class="products-grid" id="results-grid">${items.map((p) => renderProductCard(p, { showScore: true })).join("")}</div>`
        }
      </div>
    `;

    document.getElementById("results-sort-select")?.addEventListener("change", (e) => {
      currentSort = e.target.value;
      draw();
    });
    const grid = document.getElementById("results-grid");
    if (grid) attachProductCardHandlers(grid, prodMap);
  };

  draw();
}

export async function renderDiscoverPage(container) {
  let page = 1;
  let search = "";
  let skinType = "";
  let sortBy = "review_count";
  let maxBudget = "";

  async function loadAndDraw() {
    container.innerHTML = renderLoading("Loading Sephora moisturisers...", "Fetching catalog from the Flask API.");
    try {
      const data = await api.getProducts({
        page,
        per_page: 16,
        search,
        skin_type: skinType,
        max_budget: maxBudget,
        sort_by: sortBy,
      });

      const items = data.products || [];
      const prodMap = new Map(items.map((p) => [p.product_id, p]));

      container.innerHTML = `
        <div class="container" style="padding-bottom:3rem;">
          <div class="results-header-card">
            <span class="eyebrow">Authentic Catalog · 404 Facial Moisturisers</span>
            <h1>Explore All Moisturisers</h1>
            <p>Browse every facial moisturiser in our dataset—including newly launched products awaiting customer reviews.</p>

            <form id="discover-filter-form" class="toolbar-row">
              <div class="filter-controls-bar" style="flex:1;">
                <input id="disc-search" class="form-control" style="max-width:250px;" type="search" placeholder="Search name or brand..." value="${escapeHtml(search)}" />
                <select id="disc-skin" class="form-control" style="width:auto;">
                  <option value="">All Skin Tags</option>
                  <option value="dry" ${skinType === "dry" ? "selected" : ""}>Explicit: Dry Skin</option>
                  <option value="oily" ${skinType === "oily" ? "selected" : ""}>Explicit: Oily Skin</option>
                  <option value="combination" ${skinType === "combination" ? "selected" : ""}>Explicit: Combination</option>
                  <option value="normal" ${skinType === "normal" ? "selected" : ""}>Explicit: Normal Skin</option>
                </select>
                <input id="disc-budget" class="form-control" style="max-width:165px;" type="number" min="0" placeholder="Max INR (e.g. 5000)" value="${escapeHtml(maxBudget)}" />
                <select id="disc-sort" class="form-control" style="width:auto;">
                  <option value="review_count" ${sortBy === "review_count" ? "selected" : ""}>Most Reviewed</option>
                  <option value="rating" ${sortBy === "rating" ? "selected" : ""}>Highest Rated</option>
                  <option value="price_asc" ${sortBy === "price_asc" ? "selected" : ""}>Price: Low to High</option>
                  <option value="price_desc" ${sortBy === "price_desc" ? "selected" : ""}>Price: High to Low</option>
                  <option value="name" ${sortBy === "name" ? "selected" : ""}>Name (A–Z)</option>
                </select>
                <button type="submit" class="btn btn-primary btn-sm">Apply</button>
              </div>
              <span style="font-size:0.86rem;font-weight:600;">${data.total_items} products</span>
            </form>
          </div>

          ${
            items.length === 0
              ? renderEmptyState("No products match those filters", "Try clearing your search or raising your maximum INR budget.", "#/discover", "Reset Filters")
              : `<div class="products-grid" id="discover-grid">${items.map((p) => renderProductCard(p)).join("")}</div>`
          }

          ${
            data.total_pages > 1
              ? `
                <div style="display:flex;justify-content:center;align-items:center;gap:1rem;margin-top:2rem;">
                  <button type="button" class="btn btn-outline btn-sm" id="disc-prev" ${page <= 1 ? "disabled" : ""}>Previous</button>
                  <span style="font-size:0.9rem;font-weight:600;">Page ${page} of ${data.total_pages}</span>
                  <button type="button" class="btn btn-outline btn-sm" id="disc-next" ${page >= data.total_pages ? "disabled" : ""}>Next</button>
                </div>
              `
              : ""
          }
        </div>
      `;

      document.getElementById("discover-filter-form")?.addEventListener("submit", (e) => {
        e.preventDefault();
        search = document.getElementById("disc-search").value.trim();
        skinType = document.getElementById("disc-skin").value;
        maxBudget = document.getElementById("disc-budget").value.trim();
        sortBy = document.getElementById("disc-sort").value;
        page = 1;
        loadAndDraw();
      });

      document.getElementById("disc-prev")?.addEventListener("click", () => {
        if (page > 1) {
          page -= 1;
          loadAndDraw();
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });
      document.getElementById("disc-next")?.addEventListener("click", () => {
        if (page < data.total_pages) {
          page += 1;
          loadAndDraw();
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });

      const grid = document.getElementById("discover-grid");
      if (grid) attachProductCardHandlers(grid, prodMap);

      const emptyResetBtn = container.querySelector('.empty-panel a[href="#/discover"]');
      emptyResetBtn?.addEventListener("click", (e) => {
        e.preventDefault();
        page = 1;
        search = "";
        skinType = "";
        maxBudget = "";
        sortBy = "review_count";
        loadAndDraw();
      });
    } catch (err) {
      container.innerHTML = renderErrorState(err.message, "retry-discover-btn");
      document.getElementById("retry-discover-btn")?.addEventListener("click", loadAndDraw);
    }
  }

  await loadAndDraw();
}

export async function renderSavedPage(container) {
  if (!state.user) {
    container.innerHTML = `
      <div class="container section">
        ${renderEmptyState(
          "Sign in to view your saved moisturisers",
          "Your saved favourites are securely tied to your personal SEPHORA account.",
          "#/login",
          "Go to Login"
        )}
      </div>
    `;
    return;
  }

  container.innerHTML = renderLoading("Loading your saved moisturisers...", "Fetching your personal favourites from the database.");
  try {
    const data = await api.getSavedProducts();
    const items = data.products || [];
    const prodMap = new Map(items.map((p) => [p.product_id, p]));

    container.innerHTML = `
      <div class="container" style="padding-bottom:3rem;">
        <div class="results-header-card">
          <span class="eyebrow">Your Personal Collection</span>
          <h1>Saved Moisturisers (${items.length})</h1>
          <p>Products saved to your account (${escapeHtml(state.user.email)}). Only visible to you while signed in.</p>
        </div>
        ${
          items.length === 0
            ? renderEmptyState(
                "No saved moisturisers yet",
                "Tap the heart icon on any moisturiser card or product page to save it here.",
                "#/discover",
                "Explore Products"
              )
            : `<div class="products-grid" id="saved-grid">${items.map((p) => renderProductCard(p)).join("")}</div>`
        }
      </div>
    `;

    const grid = document.getElementById("saved-grid");
    if (grid) attachProductCardHandlers(grid, prodMap);
  } catch (err) {
    container.innerHTML = renderErrorState(err.message, "retry-saved-btn");
    document.getElementById("retry-saved-btn")?.addEventListener("click", () => renderSavedPage(container));
  }
}
