/**
 * Reusable UI components with strict product-image authenticity.
 */

import { state, toggleCompareProduct, toggleSaveProduct } from "./state.js";
import { resolveProductImage } from "./productImages.js";

export function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "Price unavailable";
  }
  return `₹${Number(val).toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

export function formatUSD(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "";
  }
  return `$${Number(val).toFixed(2)} USD`;
}

export function formatRating(product) {
  const rat = product.avg_review_rating ?? product.rating;
  if (rat === null || rat === undefined) {
    return "No customer ratings yet";
  }
  const cnt = product.review_count ?? 0;
  return `${Number(rat).toFixed(2)} ★ (${Number(cnt).toLocaleString()} reviews)`;
}

function getBrandInitials(brandName) {
  const words = String(brandName || "S")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (words.length >= 2) return (words[0][0] + words[1][0]).toUpperCase();
  return String(words[0] || "S").slice(0, 2).toUpperCase();
}

function getBrandVariantClass(productId) {
  let hash = 0;
  const s = String(productId || "");
  for (let i = 0; i < s.length; i += 1) {
    hash = (hash * 31 + s.charCodeAt(i)) % 4;
  }
  return `variant-${hash}`;
}

/**
 * Render authentic original product image matched strictly to product_id.
 * Never duplicates another product's image or displays a generic illustration.
 * When an original photograph is unavailable, renders a product-specific fallback card.
 */
export function renderProductVisual(product, containerClass = "product-visual-box") {
  const pid = escapeHtml(product.product_id);
  const brand = escapeHtml(product.brand_name);
  const name = escapeHtml(product.product_name);
  const category = escapeHtml(product.tertiary_category || "Facial Moisturiser");
  const sizeTxt = product.size ? ` · ${escapeHtml(product.size)}` : "";
  const initials = escapeHtml(getBrandInitials(product.brand_name));
  const variantClass = getBrandVariantClass(product.product_id);
  const resolvedImage = resolveProductImage(product);

  const fallbackMarkup = (hiddenInitially = false) => `
    <div class="product-monograph" ${hiddenInitially ? 'style="display:none;"' : ""} data-product-id="${pid}">
      <span class="monograph-crest" aria-hidden="true">${initials}</span>
      <span class="monograph-brand">${brand}</span>
      <span class="monograph-title">${name}</span>
      <span class="monograph-id">${category}${sizeTxt} · ${pid}</span>
      <span class="monograph-status">Original photo unavailable in dataset</span>
    </div>
  `;

  if (resolvedImage) {
    const resolvedBundle = typeof resolveProductImage.all === "function" ? resolveProductImage.all(product) : { main: resolvedImage, secondary: null, images: [resolvedImage], source: null, secondarySource: null };
    const isDetailGallery = String(containerClass).includes("detail-gallery");
    if (isDetailGallery) {
      const safeMain = escapeHtml(resolvedBundle.main || resolvedImage);
      const safeSecondary = resolvedBundle.secondary ? escapeHtml(resolvedBundle.secondary) : "";
      const mainSrcLabel = resolvedBundle.source ? `Verified packaging photo (${escapeHtml(resolvedBundle.source)})` : "Verified product packaging photo";
      const secSrcLabel = resolvedBundle.secondarySource ? `Alternate view (${escapeHtml(resolvedBundle.secondarySource)})` : "Alternate product view";
      const thumbsHtml = safeSecondary
        ? `
          <div class="detail-thumbs" role="group" aria-label="Product packaging images">
            <button type="button" class="detail-thumb-btn is-active" data-img-src="${safeMain}" data-caption="${mainSrcLabel}" aria-label="View main packaging photo" aria-pressed="true">
              <img src="${safeMain}" alt="${brand} ${name} main view" loading="lazy" />
            </button>
            <button type="button" class="detail-thumb-btn" data-img-src="${safeSecondary}" data-caption="${secSrcLabel}" aria-label="View alternate packaging photo" aria-pressed="false">
              <img src="${safeSecondary}" alt="${brand} ${name} alternate view" loading="lazy" />
            </button>
          </div>
        `
        : "";
      return `
        <div class="${containerClass} ${variantClass}">
          <div class="detail-gallery-stage">
            <img
              id="detail-main-img"
              src="${safeMain}"
              alt="${brand} ${name}"
              loading="lazy"
              data-product-id="${pid}"
              onerror="this.style.display='none'; this.parentElement.nextElementSibling.style.display='flex';"
            />
          </div>
          ${fallbackMarkup(true)}
          ${thumbsHtml}
          <p class="detail-source-caption" id="detail-img-caption">${mainSrcLabel}</p>
        </div>
      `;
    }
    const safeUrl = escapeHtml(resolvedImage);
    return `
      <div class="${containerClass} ${variantClass}">
        <img
          src="${safeUrl}"
          alt="${brand} ${name}"
          loading="lazy"
          data-product-id="${pid}"
          onerror="this.style.display='none'; this.nextElementSibling.style.display='flex';"
        />
        ${fallbackMarkup(true)}
      </div>
    `;
  }

  return `<div class="${containerClass} ${variantClass}">${fallbackMarkup(false)}</div>`;
}

export function renderProductCard(product, options = {}) {
  const { showScore = false } = options;
  const pid = product.product_id;
  const isSaved = state.savedIds.has(pid);
  const isCompared = state.compareList.some((p) => p.product_id === pid);

  const matchedPrefs = Array.isArray(product.matched_preferred_ingredients)
    ? product.matched_preferred_ingredients
    : [];
  const highlights = Array.isArray(product.highlights) ? product.highlights.slice(0, 3) : [];

  const scoreHtml =
    showScore && product.recommendation_score !== undefined && product.recommendation_score !== null
      ? `<span class="score-pill" title="Hybrid Recommendation Score">Match ${Math.round(Number(product.recommendation_score) * 100)}%</span>`
      : "";

  const coldStartHtml =
    product.has_reviews === false
      ? `<span class="cold-start-pill">New / Unreviewed</span>`
      : "";

  const visualHtml = renderProductVisual(product);
  const visualWithBadges = visualHtml.replace(
    /<div class="product-visual-box([^"]*)">/,
    `<div class="product-visual-box$1">${coldStartHtml}${scoreHtml}`
  );

  const tagsHtml = [
    ...matchedPrefs.map((m) => `<span class="tag-pill match">✓ ${escapeHtml(m)}</span>`),
    ...highlights
      .filter((h) => !matchedPrefs.some((m) => m.toLowerCase() === h.toLowerCase()))
      .slice(0, Math.max(0, 3 - matchedPrefs.length))
      .map((h) => `<span class="tag-pill">${escapeHtml(h)}</span>`),
  ].join("");

  return `
    <article class="product-card" data-product-id="${escapeHtml(pid)}">
      ${visualWithBadges}
      <div class="product-card-body">
        <div class="product-brand">${escapeHtml(product.brand_name)}</div>
        <h3 class="product-title">${escapeHtml(product.product_name)}</h3>
        <div class="product-price-row">
          <span class="price-inr">${formatINR(product.price_inr)}</span>
          <span class="price-usd">${formatUSD(product.price_usd)}</span>
        </div>
        <div class="rating-row">${formatRating(product)}</div>
        <div class="tag-list">${tagsHtml || `<span class="tag-pill">${product.ingredients_available ? `${product.ingredients.length} ingredients` : "Ingredients unavailable"}</span>`}</div>
        <div class="product-card-actions">
          <a href="#/product/${encodeURIComponent(pid)}" class="btn btn-primary btn-sm" style="flex:1;">View Details</a>
          <button
            type="button"
            class="icon-action-btn ${isCompared ? "active" : ""}"
            data-action="compare"
            data-pid="${escapeHtml(pid)}"
            aria-pressed="${isCompared}"
            title="Add to comparison"
          >${isCompared ? "✓ Compare" : "+ Compare"}</button>
          <button
            type="button"
            class="icon-action-btn ${isSaved ? "active" : ""}"
            data-action="save"
            data-pid="${escapeHtml(pid)}"
            aria-pressed="${isSaved}"
            title="Save for session"
          >${isSaved ? "♥" : "♡"}</button>
        </div>
      </div>
    </article>
  `;
}

export function attachProductCardHandlers(rootEl, productMap) {
  rootEl.querySelectorAll("[data-action='compare']").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-pid");
      const prod = productMap.get(pid);
      if (prod) {
        toggleCompareProduct(prod);
        const nowCompared = state.compareList.some((p) => p.product_id === pid);
        btn.classList.toggle("active", nowCompared);
        btn.setAttribute("aria-pressed", String(nowCompared));
        btn.textContent = nowCompared ? "✓ Compare" : "+ Compare";
      }
    });
  });

  rootEl.querySelectorAll("[data-action='save']").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-pid");
      const prod = productMap.get(pid);
      if (prod) {
        toggleSaveProduct(pid, prod.product_name);
        const nowSaved = state.savedIds.has(pid);
        btn.classList.toggle("active", nowSaved);
        btn.setAttribute("aria-pressed", String(nowSaved));
        btn.textContent = nowSaved ? "♥" : "♡";
      }
    });
  });
}

export function renderLoading(title = "Finding your skincare matches...", subtitle = "Analyzing ingredients, customer reviews, and your skin profile.") {
  return `
    <div class="loading-panel" role="status" aria-live="polite">
      <div class="spinner" aria-hidden="true"></div>
      <h3>${escapeHtml(title)}</h3>
      <p>${escapeHtml(subtitle)}</p>
    </div>
  `;
}

export function renderEmptyState(title, message, actionHref = "#/quiz", actionLabel = "Adjust Preferences") {
  return `
    <div class="empty-panel">
      <h3>${escapeHtml(title)}</h3>
      <p>${escapeHtml(message)}</p>
      <a href="${escapeHtml(actionHref)}" class="btn btn-primary">${escapeHtml(actionLabel)}</a>
    </div>
  `;
}

export function renderErrorState(message, retryId = null) {
  return `
    <div class="error-panel" role="alert">
      <h3>Something went wrong</h3>
      <p>${escapeHtml(message)}</p>
      <div style="display:flex;gap:0.75rem;justify-content:center;flex-wrap:wrap;">
        ${retryId ? `<button type="button" class="btn btn-primary" id="${escapeHtml(retryId)}">Try Again</button>` : ""}
        <a href="#/" class="btn btn-outline">Back to Home</a>
      </div>
    </div>
  `;
}
