/**
 * Centralized Flask API service layer for SEPHORA — Care That Feels Like You.
 * Consumes real Phase 6 endpoints without hardcoding product or recommendation data.
 */

const API_BASE =
  window.location.port === "5000" || window.location.pathname.startsWith("/") && window.location.hostname === "127.0.0.1" && window.location.port === "5000"
    ? "/api"
    : window.location.origin.includes(":5000")
      ? "/api"
      : "http://127.0.0.1:5000/api";

export class ApiError extends Error {
  constructor(message, status = 0, details = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 15000);

  try {
    const response = await fetch(url, {
      ...options,
      credentials: "include",
      signal: controller.signal,
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });

    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (!response.ok) {
      const msg =
        (data && (data.error || data.message)) ||
        `Request failed with status ${response.status}.`;
      throw new ApiError(msg, response.status, data ? data.details : null);
    }
    return data;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err.name === "AbortError") {
      throw new ApiError("The request timed out. Please try again.", 408);
    }
    throw new ApiError(
      "Unable to reach the SEPHORA recommendation service. Please ensure the Flask backend is running on port 5000.",
      0
    );
  } finally {
    window.clearTimeout(timer);
  }
}

let cachedFilters = null;

export const api = {
  getHealth() {
    return request("/health");
  },

  async getFilters(forceRefresh = false) {
    if (cachedFilters && !forceRefresh) return cachedFilters;
    const data = await request("/filters");
    cachedFilters = data;
    return data;
  },

  getProducts(params = {}) {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && String(v).trim() !== "") {
        qs.set(k, String(v));
      }
    });
    const query = qs.toString();
    return request(`/products${query ? `?${query}` : ""}`);
  },

  getProductById(productId) {
    return request(`/products/${encodeURIComponent(productId)}`);
  },

  getSimilarProducts(productId, limit = 4) {
    return request(`/products/${encodeURIComponent(productId)}/similar?limit=${limit}`);
  },

  getRecommendations(payload) {
    return request("/recommendations", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  register(payload) {
    return request("/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  login(payload) {
    return request("/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  logout() {
    return request("/auth/logout", {
      method: "POST",
    });
  },

  getCurrentUser() {
    return request("/auth/me");
  },

  getSavedProducts() {
    return request("/user/saved");
  },

  saveProduct(productId) {
    return request("/user/saved", {
      method: "POST",
      body: JSON.stringify({ product_id: productId }),
    });
  },

  unsaveProduct(productId) {
    return request(`/user/saved/${encodeURIComponent(productId)}`, {
      method: "DELETE",
    });
  },

  getUserPreferences() {
    return request("/user/preferences");
  },

  saveUserPreferences(payload) {
    return request("/user/preferences", {
      method: "PUT",
      body: JSON.stringify(payload),
    });
  },
};
