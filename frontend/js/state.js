/**
 * Client-side UI state store synchronized with SQLite backend sessions.
 */

import { api } from "./api.js";

function defaultPreferences() {
  return {
    skin_type: "",
    min_budget: 500,
    max_budget: 6000,
    preferred_ingredients: [],
    avoid_ingredients: [],
    liked_products: [],
    liked_product_objects: [],
    limit: 12,
  };
}

export const state = {
  user: null,
  authInitialized: false,
  quizStep: 1,
  preferences: defaultPreferences(),
  recommendationResult: null,
  lastRecommendationPayload: null,
  compareList: [], // up to 4 product objects
  savedIds: new Set(),
  listeners: new Set(),
};

export function subscribe(fn) {
  state.listeners.add(fn);
  return () => state.listeners.delete(fn);
}

export function notify() {
  state.listeners.forEach((fn) => {
    try {
      fn(state);
    } catch (e) {
      console.error("State subscriber error:", e);
    }
  });
}

export function showToast(message) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  container.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, 3400);
}

export async function syncAuthenticatedData() {
  if (!state.user) {
    state.savedIds = new Set();
    notify();
    return;
  }
  try {
    const [savedResp, prefsResp] = await Promise.all([
      api.getSavedProducts(),
      api.getUserPreferences(),
    ]);
    state.savedIds = new Set(savedResp.saved_product_ids || []);
    if (prefsResp && prefsResp.preferences) {
      const p = prefsResp.preferences;
      state.preferences = {
        ...defaultPreferences(),
        skin_type: p.skin_type ? p.skin_type.charAt(0).toUpperCase() + p.skin_type.slice(1) : "",
        min_budget: p.min_budget ?? 500,
        max_budget: p.max_budget ?? 6000,
        preferred_ingredients: p.preferred_ingredients || [],
        avoid_ingredients: p.avoid_ingredients || [],
        liked_products: p.liked_products || [],
        liked_product_objects: [],
      };
    }
  } catch (err) {
    console.warn("Unable to sync authenticated user data:", err);
  }
  notify();
}

export async function applyAuthenticatedUser(user) {
  state.user = user;
  state.recommendationResult = null;
  state.lastRecommendationPayload = null;
  state.savedIds = new Set();
  await syncAuthenticatedData();
}

export async function hydrateSession() {
  try {
    const me = await api.getCurrentUser();
    if (me && me.authenticated && me.user) {
      state.user = me.user;
      await syncAuthenticatedData();
    } else {
      state.user = null;
      state.savedIds = new Set();
    }
  } catch {
    state.user = null;
  } finally {
    state.authInitialized = true;
    notify();
  }
}

export async function logoutUser() {
  try {
    await api.logout();
  } finally {
    state.user = null;
    state.savedIds = new Set();
    state.preferences = defaultPreferences();
    state.recommendationResult = null;
    state.lastRecommendationPayload = null;
    state.quizStep = 1;
    notify();
  }
}

export async function toggleSaveProduct(productId, productName) {
  const wasSaved = state.savedIds.has(productId);

  if (state.user) {
    try {
      if (wasSaved) {
        const res = await api.unsaveProduct(productId);
        state.savedIds = new Set(res.saved_product_ids || []);
        showToast(`Removed "${productName}" from your saved products.`);
      } else {
        const res = await api.saveProduct(productId);
        state.savedIds = new Set(res.saved_product_ids || []);
        showToast(`Saved "${productName}" to your account.`);
      }
      notify();
      return;
    } catch (err) {
      showToast(err.message || "Unable to update saved products.");
      return;
    }
  }

  // Guest fallback for current browser session
  if (wasSaved) {
    state.savedIds.delete(productId);
    showToast(`Removed "${productName}" from session favourites.`);
  } else {
    state.savedIds.add(productId);
    showToast(`Saved "${productName}" for this session. Log in to save to your account.`);
  }
  notify();
}

export function toggleCompareProduct(product) {
  const idx = state.compareList.findIndex((p) => p.product_id === product.product_id);
  if (idx >= 0) {
    state.compareList.splice(idx, 1);
    showToast(`Removed "${product.product_name}" from comparison.`);
  } else {
    if (state.compareList.length >= 4) {
      showToast("You can compare up to 4 moisturisers at once.");
      return;
    }
    state.compareList.push(product);
    showToast(`Added "${product.product_name}" to comparison.`);
  }
  notify();
}

export function clearCompareList() {
  state.compareList = [];
  notify();
}
