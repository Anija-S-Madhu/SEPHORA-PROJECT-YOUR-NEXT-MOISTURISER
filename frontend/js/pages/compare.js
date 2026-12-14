/**
 * Product Comparison page (#/compare) — side-by-side table on desktop, stacked cards on mobile.
 */

import { clearCompareList, state, toggleCompareProduct } from "../state.js";
import {
  escapeHtml,
  formatINR,
  formatRating,
  formatUSD,
  renderEmptyState,
  renderProductVisual,
} from "../components.js";

function getSuitabilityText(p) {
  const suit = p.explicit_skin_suitability || {};
  const yes = Object.entries(suit)
    .filter(([, v]) => v === true)
    .map(([k]) => k.charAt(0).toUpperCase() + k.slice(1));
  return yes.length > 0 ? yes.join(", ") : "Not explicitly tagged";
}

export function renderComparePage(container) {
  const items = state.compareList;

  if (!items || items.length === 0) {
    container.innerHTML = `
      <div class="container section">
        ${renderEmptyState(
          "Your comparison list is empty",
          "Select '+ Compare' on any moisturiser card from your recommendations or the product explorer to compare up to 4 formulas side by side.",
          "#/discover",
          "Browse Moisturisers"
        )}
      </div>
    `;
    return;
  }

  const desktopCols = items
    .map(
      (p) => `
      <td>
        ${renderProductVisual(p)}
        <div style="margin-top:0.75rem;">
          <a href="#/product/${encodeURIComponent(p.product_id)}" style="font-weight:700;text-decoration:underline;">View Details</a>
          <button type="button" class="btn btn-ghost btn-sm" data-rm-compare="${escapeHtml(p.product_id)}" style="margin-left:0.5rem;">Remove</button>
        </div>
      </td>
    `
    )
    .join("");

  const mobileCards = items
    .map(
      (p) => `
      <article class="feature-card">
        ${renderProductVisual(p)}
        <div style="margin-top:1rem;">
          <span class="eyebrow">${escapeHtml(p.brand_name)}</span>
          <h3>${escapeHtml(p.product_name)}</h3>
          <p><strong>Price:</strong> ${formatINR(p.price_inr)} (${formatUSD(p.price_usd)})</p>
          <p><strong>Rating & Reviews:</strong> ${formatRating(p)}</p>
          <p><strong>Explicit Skin Suitability:</strong> ${escapeHtml(getSuitabilityText(p))}</p>
          <p><strong>Recommendation Score:</strong> ${p.recommendation_score !== undefined && p.recommendation_score !== null ? `${Math.round(Number(p.recommendation_score) * 100)}%` : "Not applicable"}</p>
          <p><strong>Top Ingredients:</strong> ${p.ingredients_available ? escapeHtml(p.ingredients.slice(0, 8).join(", ")) : "Information not available"}</p>
          <div style="display:flex;gap:0.5rem;margin-top:0.75rem;">
            <a href="#/product/${encodeURIComponent(p.product_id)}" class="btn btn-primary btn-sm">View Details</a>
            <button type="button" class="btn btn-outline btn-sm" data-rm-compare="${escapeHtml(p.product_id)}">Remove</button>
          </div>
        </div>
      </article>
    `
    )
    .join("");

  container.innerHTML = `
    <div class="container section" style="padding-top:2rem;">
      <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:1rem;margin-bottom:1.5rem;">
        <div>
          <span class="eyebrow">Side-by-Side Comparison</span>
          <h1>Compare Moisturisers (${items.length}/4)</h1>
          <p style="margin:0;">Comparing authentic formulations, prices, ratings, and suitability details.</p>
        </div>
        <div style="display:flex;gap:0.65rem;">
          <button type="button" class="btn btn-outline btn-sm" id="compare-clear-all">Clear All</button>
          <a href="#/discover" class="btn btn-primary btn-sm">Add More</a>
        </div>
      </div>

      <div class="compare-table-wrap">
        <table class="compare-table">
          <tbody>
            <tr>
              <th>Product Visual</th>
              ${desktopCols}
            </tr>
            <tr>
              <th>Product Name</th>
              ${items.map((p) => `<td><strong>${escapeHtml(p.product_name)}</strong></td>`).join("")}
            </tr>
            <tr>
              <th>Brand</th>
              ${items.map((p) => `<td>${escapeHtml(p.brand_name)}</td>`).join("")}
            </tr>
            <tr>
              <th>Estimated Price</th>
              ${items.map((p) => `<td><strong>${formatINR(p.price_inr)}</strong><br><span style="font-size:0.8rem;color:var(--cocoa-55);">${formatUSD(p.price_usd)}</span></td>`).join("")}
            </tr>
            <tr>
              <th>Rating & Reviews</th>
              ${items.map((p) => `<td>${formatRating(p)}${p.recommendation_pct !== null ? `<br><span style="font-size:0.8rem;">Recommended: ${Number(p.recommendation_pct).toFixed(1)}%</span>` : ""}</td>`).join("")}
            </tr>
            <tr>
              <th>Recommendation Score</th>
              ${items.map((p) => `<td>${p.recommendation_score !== undefined && p.recommendation_score !== null ? `<strong>${Math.round(Number(p.recommendation_score) * 100)}%</strong>` : "N/A (browse item)"}</td>`).join("")}
            </tr>
            <tr>
              <th>Explicit Skin Suitability</th>
              ${items.map((p) => `<td>${escapeHtml(getSuitabilityText(p))}</td>`).join("")}
            </tr>
            <tr>
              <th>Highlights</th>
              ${items.map((p) => `<td>${p.highlights?.length ? escapeHtml(p.highlights.slice(0, 5).join(", ")) : "Information not available"}</td>`).join("")}
            </tr>
            <tr>
              <th>Key Ingredients</th>
              ${items.map((p) => `<td>${p.ingredients_available ? `${escapeHtml(p.ingredients.slice(0, 10).join(", "))}${p.ingredients.length > 10 ? ` (+${p.ingredients.length - 10} more)` : ""}` : "Information not available"}</td>`).join("")}
            </tr>
          </tbody>
        </table>
      </div>

      <div class="compare-mobile-cards">
        ${mobileCards}
      </div>
    </div>
  `;

  container.querySelectorAll("[data-rm-compare]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-rm-compare");
      const target = state.compareList.find((p) => p.product_id === pid);
      if (target) {
        toggleCompareProduct(target);
        renderComparePage(container);
      }
    });
  });

  document.getElementById("compare-clear-all")?.addEventListener("click", () => {
    clearCompareList();
    renderComparePage(container);
  });
}
