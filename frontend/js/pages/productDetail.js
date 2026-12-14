/**
 * Dedicated Product Details page (#/product/<product_id>)
 * Fetches real product info & similar moisturisers from Flask API.
 */

import { api } from "../api.js";
import { state, toggleCompareProduct, toggleSaveProduct } from "../state.js";
import {
  attachProductCardHandlers,
  escapeHtml,
  formatINR,
  formatUSD,
  renderErrorState,
  renderLoading,
  renderProductCard,
  renderProductVisual,
} from "../components.js";

function formatSuitabilityMap(suitMap) {
  if (!suitMap) return "Information not available.";
  const labels = [];
  Object.entries(suitMap).forEach(([skin, val]) => {
    if (val === true) labels.push(`✓ Explicit badge: ${skin}`);
    else if (val === false) labels.push(`✕ Not listed for ${skin}`);
  });
  return labels.length > 0 ? labels.join(" · ") : "Explicit suitability tag not provided in dataset.";
}

export async function renderProductDetailPage(container, productId) {
  container.innerHTML = renderLoading("Loading moisturiser details...", "Fetching ingredients, customer review metrics, and similar formulas.");

  try {
    const [detailResp, simResp] = await Promise.all([
      api.getProductById(productId),
      api.getSimilarProducts(productId, 4),
    ]);

    const p = detailResp.product;
    const similar = simResp.similar_products || [];
    const simMap = new Map(similar.map((item) => [item.product_id, item]));

    // Preserve any recommendation_score if product came from active recommendations
    const recMatch = state.recommendationResult?.recommendations?.find((r) => r.product_id === p.product_id);
    const enrichedForCompare = recMatch ? { ...p, recommendation_score: recMatch.recommendation_score } : p;

    const isSaved = state.savedIds.has(p.product_id);
    const isCompared = state.compareList.some((c) => c.product_id === p.product_id);
    const backHref = state.recommendationResult ? "#/results" : "#/discover";
    const backLabel = state.recommendationResult ? "← Back to Recommendations" : "← Back to Products";

    const sentimentLabel =
      p.avg_sentiment_score === null || p.avg_sentiment_score === undefined
        ? "Information not available"
        : `${Number(p.avg_sentiment_score).toFixed(3)} (${p.avg_sentiment_score > 0.1 ? "Positive lean" : p.avg_sentiment_score < -0.1 ? "Negative lean" : "Balanced"})`;

    const custSkinRows = Object.entries(p.customer_skin_type_stats || {})
      .map(([skin, info]) => {
        const ratingTxt = info.avg_rating !== null ? `${Number(info.avg_rating).toFixed(2)} ★` : "N/A";
        const recTxt = info.recommendation_pct !== null ? `${Number(info.recommendation_pct).toFixed(1)}%` : "N/A";
        return `
          <div class="metric-box">
            <span style="text-transform:capitalize;">${escapeHtml(skin)} Reviewers (${info.review_count})</span>
            <strong>${ratingTxt}</strong>
            <span style="margin-top:0.15rem;">Recommended: ${recTxt}</span>
          </div>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="container section" style="padding-top:2rem;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
          <a href="${backHref}" class="btn btn-ghost btn-sm">${backLabel}</a>
          <span class="monograph-id">Product ID: ${escapeHtml(p.product_id)}</span>
        </div>

        <article class="detail-grid">
          <div class="detail-visual">
            ${renderProductVisual(p, "product-visual-box detail-gallery")}
          </div>

          <div>
            <span class="eyebrow">${escapeHtml(p.brand_name)} · ${escapeHtml(p.tertiary_category || "Facial Moisturiser")}</span>
            <h1 style="font-size:clamp(1.85rem,3vw,2.65rem);">${escapeHtml(p.product_name)}</h1>

            <div style="display:flex;align-items:baseline;gap:1rem;margin:0.75rem 0;">
              <span style="font-size:1.55rem;font-weight:700;">${formatINR(p.price_inr)}</span>
              <span style="font-size:0.95rem;color:var(--cocoa-55);">${formatUSD(p.price_usd)}${p.size ? ` · ${escapeHtml(p.size)}` : ""}</span>
            </div>
            <p style="font-size:0.8rem;color:var(--cocoa-55);margin-bottom:1.1rem;">${escapeHtml(p.price_note || "")}</p>

            <div style="display:flex;gap:0.75rem;flex-wrap:wrap;margin-bottom:1.25rem;">
              <button type="button" class="btn btn-primary btn-sm" id="detail-compare-btn">
                ${isCompared ? "✓ Added to Comparison" : "+ Add to Comparison"}
              </button>
              <button type="button" class="btn btn-outline btn-sm" id="detail-save-btn">
                ${isSaved ? (state.user ? "♥ Saved" : "♥ Saved for Session") : "♡ Save Product"}
              </button>
            </div>

            <div class="detail-metrics-grid">
              <div class="metric-box">
                <span>Average Rating</span>
                <strong>${p.avg_review_rating !== null ? `${Number(p.avg_review_rating).toFixed(2)} ★` : "Not available"}</strong>
              </div>
              <div class="metric-box">
                <span>Customer Reviews</span>
                <strong>${p.has_reviews ? Number(p.review_count).toLocaleString() : "0 (No reviews yet)"}</strong>
              </div>
              <div class="metric-box">
                <span>Would Recommend</span>
                <strong>${p.recommendation_pct !== null ? `${Number(p.recommendation_pct).toFixed(1)}%` : "Not available"}</strong>
              </div>
            </div>

            <div style="margin-bottom:1.1rem;">
              <h3 style="font-size:1.1rem;margin-bottom:0.3rem;">Product Description</h3>
              <p style="font-size:0.9rem;">${escapeHtml(p.description || "Information not available in the Sephora dataset.")}</p>
            </div>

            <div style="margin-bottom:1.1rem;">
              <h3 style="font-size:1.1rem;margin-bottom:0.3rem;">Explicit Skin Suitability</h3>
              <p style="font-size:0.9rem;">${escapeHtml(formatSuitabilityMap(p.explicit_skin_suitability))}</p>
            </div>

            <div style="margin-bottom:1.1rem;">
              <h3 style="font-size:1.1rem;margin-bottom:0.3rem;">Review Sentiment</h3>
              <p style="font-size:0.9rem;">${escapeHtml(sentimentLabel)}</p>
            </div>

            <div>
              <h3 style="font-size:1.1rem;margin-bottom:0.4rem;">Highlights</h3>
              <div class="tag-list">
                ${
                  p.highlights && p.highlights.length > 0
                    ? p.highlights.map((h) => `<span class="tag-pill">${escapeHtml(h)}</span>`).join("")
                    : `<span class="tag-pill">Information not available</span>`
                }
              </div>
            </div>
          </div>
        </article>

        <!-- Customer Skin-Type Breakdown -->
        <section style="margin-bottom:2.5rem;">
          <div class="feature-card">
            <h2>Customer Review Breakdown by Skin Type</h2>
            <p style="font-size:0.86rem;">${escapeHtml(p.skin_type_disclaimer || "")}</p>
            <div class="cards-grid-4">
              ${custSkinRows}
            </div>
          </div>
        </section>

        <!-- Ingredients Section -->
        <section style="margin-bottom:3rem;">
          <div class="feature-card">
            <h2>Ingredients (${p.ingredients_available ? `${p.ingredients.length} normalised ingredients` : "Information not available"})</h2>
            ${
              p.ingredients_available && p.ingredients.length > 0
                ? `<div class="ingredient-pills-wrap">${p.ingredients.map((ing) => `<span class="tag-pill">${escapeHtml(ing)}</span>`).join("")}</div>`
                : `<p>Ingredient information is not available for this product in the dataset.</p>`
            }
          </div>
        </section>

        <!-- Similar Products -->
        <section>
          <div class="section-header" style="text-align:left;margin:0 0 1.5rem;">
            <span class="eyebrow">Content-Based Similarity</span>
            <h2>Similar Moisturisers</h2>
            <p>Moisturisers sharing close ingredient formulations, highlights, and price profile.</p>
          </div>
          <div class="products-grid" id="similar-products-grid">
            ${similar.map((item) => renderProductCard({ ...item, recommendation_score: item.similarity_score }, { showScore: true })).join("")}
          </div>
        </section>
      </div>
    `;

    // Clean inner visual box styling inside detail-visual & bind dual-image gallery thumbs
    const innerVisual = container.querySelector(".detail-visual .product-visual-box");
    if (innerVisual) {
      innerVisual.style.width = "100%";
      innerVisual.style.height = "auto";
      innerVisual.style.minHeight = "300px";
      innerVisual.style.borderBottom = "none";
      innerVisual.style.background = "transparent";
      innerVisual.style.display = "flex";
      innerVisual.style.flexDirection = "column";
      innerVisual.style.alignItems = "center";
      innerVisual.style.gap = "0.85rem";
    }
    const mainGalleryImg = document.getElementById("detail-main-img");
    const captionEl = document.getElementById("detail-img-caption");
    container.querySelectorAll(".detail-thumb-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextSrc = btn.getAttribute("data-img-src");
        const nextCap = btn.getAttribute("data-caption");
        if (mainGalleryImg && nextSrc) {
          mainGalleryImg.style.display = "block";
          mainGalleryImg.src = nextSrc;
        }
        if (captionEl && nextCap) captionEl.textContent = nextCap;
        container.querySelectorAll(".detail-thumb-btn").forEach((b) => {
          b.classList.remove("is-active");
          b.setAttribute("aria-pressed", "false");
        });
        btn.classList.add("is-active");
        btn.setAttribute("aria-pressed", "true");
      });
    });

    document.getElementById("detail-compare-btn")?.addEventListener("click", (e) => {
      toggleCompareProduct(enrichedForCompare);
      const nowC = state.compareList.some((c) => c.product_id === p.product_id);
      e.target.textContent = nowC ? "✓ Added to Comparison" : "+ Add to Comparison";
    });

    document.getElementById("detail-save-btn")?.addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      await toggleSaveProduct(p.product_id, p.product_name);
      const nowS = state.savedIds.has(p.product_id);
      btn.textContent = nowS ? (state.user ? "♥ Saved" : "♥ Saved for Session") : "♡ Save Product";
    });

    const simGrid = document.getElementById("similar-products-grid");
    if (simGrid) attachProductCardHandlers(simGrid, simMap);
  } catch (err) {
    container.innerHTML = `<div class="container section">${renderErrorState(err.message, "retry-detail-btn")}</div>`;
    document.getElementById("retry-detail-btn")?.addEventListener("click", () => renderProductDetailPage(container, productId));
  }
}
