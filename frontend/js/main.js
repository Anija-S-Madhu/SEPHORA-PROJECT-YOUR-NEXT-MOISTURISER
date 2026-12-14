/**
 * Main SPA Router, Navigation Sync, Scroll Reveal Observer, and API Health Indicator.
 */

import { api } from "./api.js";
import { state, subscribe, clearCompareList, hydrateSession, logoutUser, showToast } from "./state.js";
import { renderHomePage } from "./pages/home.js";
import { renderLoginPage, renderSignupPage, renderForgotPasswordPage } from "./pages/auth.js";
import { renderQuizPage } from "./pages/quiz.js";
import { renderResultsPage, renderDiscoverPage, renderSavedPage } from "./pages/results.js";
import { renderProductDetailPage } from "./pages/productDetail.js";
import { renderComparePage } from "./pages/compare.js";
import { renderAboutPage } from "./pages/about.js";

let currentCleanup = null;
let revealObserver = null;

function setupScrollReveals() {
  if (revealObserver) revealObserver.disconnect();
  const els = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window) || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    els.forEach((el) => el.classList.add("visible"));
    return;
  }
  revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          revealObserver.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.1 }
  );
  els.forEach((el) => revealObserver.observe(el));
}

function updateActiveNav(route) {
  document.querySelectorAll("[data-nav]").forEach((link) => {
    const key = link.getAttribute("data-nav");
    const match =
      (key === "home" && (route === "/" || route === "")) ||
      (key === "discover" && (route === "/discover" || route === "/results")) ||
      (key === "how-it-works" && route === "/how-it-works") ||
      (key === "about" && route === "/about") ||
      (key === "login" && (route === "/login" || route === "/signup" || route === "/forgot-password"));
    link.classList.toggle("active", Boolean(match));
  });
}

function syncCompareUI() {
  const count = state.compareList.length;
  const pill = document.getElementById("nav-compare-pill");
  const navCount = document.getElementById("nav-compare-count");
  const mobCount = document.getElementById("mobile-compare-count");
  const tray = document.getElementById("compare-tray");
  const trayItems = document.getElementById("compare-tray-items");

  if (navCount) navCount.textContent = String(count);
  if (mobCount) mobCount.textContent = String(count);
  if (pill) pill.hidden = count === 0;

  if (tray && trayItems) {
    const onComparePage = window.location.hash.startsWith("#/compare");
    tray.hidden = count === 0 || onComparePage;
    trayItems.textContent = state.compareList.map((p) => p.product_name).join(" · ");
  }

  // Sync auth & saved nav controls
  const isAuth = Boolean(state.user);
  const loginLink = document.getElementById("nav-login-link");
  const getStartedBtn = document.getElementById("nav-get-started-btn");
  const userControls = document.getElementById("nav-user-controls");
  const userGreeting = document.getElementById("nav-user-greeting");
  const savedPill = document.getElementById("nav-saved-pill");
  const savedCount = document.getElementById("nav-saved-count");
  const mobGuest = document.getElementById("mobile-guest-actions");
  const mobUser = document.getElementById("mobile-user-actions");
  const mobSavedLink = document.getElementById("mobile-saved-link");
  const mobSavedCount = document.getElementById("mobile-saved-count");

  if (loginLink) loginLink.hidden = isAuth;
  if (getStartedBtn) getStartedBtn.hidden = isAuth;
  if (userControls) userControls.hidden = !isAuth;
  if (userGreeting && state.user) {
    const first = String(state.user.full_name || "Member").trim().split(/\s+/)[0];
    userGreeting.textContent = `Hi, ${first}`;
  }
  if (savedPill) savedPill.hidden = !isAuth;
  if (savedCount) savedCount.textContent = String(state.savedIds.size);
  if (mobGuest) mobGuest.hidden = isAuth;
  if (mobUser) mobUser.hidden = !isAuth;
  if (mobSavedLink) mobSavedLink.hidden = !isAuth;
  if (mobSavedCount) mobSavedCount.textContent = String(state.savedIds.size);
}

async function renderRoute() {
  const mainEl = document.getElementById("main-content");
  if (!mainEl) return;

  if (typeof currentCleanup === "function") {
    currentCleanup();
    currentCleanup = null;
  }

  const rawHash = window.location.hash.replace(/^#/, "") || "/";
  const route = rawHash.startsWith("/") ? rawHash : `/${rawHash}`;

  updateActiveNav(route);

  if (route === "/" || route === "/how-it-works") {
    currentCleanup = renderHomePage(mainEl);
    if (route === "/how-it-works") {
      window.setTimeout(() => {
        document.getElementById("how-it-works-section")?.scrollIntoView({ behavior: "smooth" });
      }, 60);
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  } else if (route === "/discover") {
    window.scrollTo({ top: 0, behavior: "auto" });
    await renderDiscoverPage(mainEl);
  } else if (route === "/quiz") {
    window.scrollTo({ top: 0, behavior: "auto" });
    await renderQuizPage(mainEl);
  } else if (route === "/results") {
    window.scrollTo({ top: 0, behavior: "auto" });
    await renderResultsPage(mainEl);
  } else if (route === "/saved") {
    window.scrollTo({ top: 0, behavior: "auto" });
    await renderSavedPage(mainEl);
  } else if (route.startsWith("/product/")) {
    const pid = decodeURIComponent(route.replace("/product/", "").split("?")[0]);
    window.scrollTo({ top: 0, behavior: "auto" });
    await renderProductDetailPage(mainEl, pid);
  } else if (route === "/compare") {
    window.scrollTo({ top: 0, behavior: "auto" });
    renderComparePage(mainEl);
  } else if (route === "/about") {
    window.scrollTo({ top: 0, behavior: "auto" });
    renderAboutPage(mainEl);
  } else if (route === "/login") {
    window.scrollTo({ top: 0, behavior: "auto" });
    renderLoginPage(mainEl);
  } else if (route === "/signup") {
    window.scrollTo({ top: 0, behavior: "auto" });
    renderSignupPage(mainEl);
  } else if (route === "/forgot-password") {
    window.scrollTo({ top: 0, behavior: "auto" });
    renderForgotPasswordPage(mainEl);
  } else {
    currentCleanup = renderHomePage(mainEl);
  }

  setupScrollReveals();
  syncCompareUI();
}

function initMobileDrawer() {
  const toggleBtn = document.getElementById("mobile-menu-toggle");
  const drawer = document.getElementById("mobile-drawer");
  if (!toggleBtn || !drawer) return;

  const setOpen = (open) => {
    drawer.hidden = !open;
    toggleBtn.setAttribute("aria-expanded", String(open));
    toggleBtn.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
  };

  toggleBtn.addEventListener("click", () => {
    setOpen(drawer.hidden);
  });

  drawer.querySelectorAll("[data-close-drawer]").forEach((el) => {
    el.addEventListener("click", () => setOpen(false));
  });
}

async function checkFooterHealth() {
  const statusEl = document.getElementById("footer-api-status");
  if (!statusEl) return;
  try {
    const data = await api.getHealth();
    statusEl.textContent = `API Online · ${data.total_products} Moisturisers Ready`;
  } catch {
    statusEl.textContent = "API Offline · Start Flask backend on port 5000";
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  initMobileDrawer();
  subscribe(syncCompareUI);
  document.getElementById("clear-compare-btn")?.addEventListener("click", clearCompareList);

  const handleLogout = async () => {
    await logoutUser();
    showToast("Logged out successfully.");
    window.location.hash = "#/login";
  };
  document.getElementById("nav-logout-btn")?.addEventListener("click", handleLogout);
  document.getElementById("mobile-logout-btn")?.addEventListener("click", handleLogout);

  window.addEventListener("hashchange", renderRoute);
  await hydrateSession();
  await renderRoute();
  checkFooterHealth();
});
