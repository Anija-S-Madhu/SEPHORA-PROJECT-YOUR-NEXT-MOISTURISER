/**
 * Login, Sign Up, and Forgot Password pages connected to persistent SQLite auth APIs.
 */

import { api } from "../api.js";
import { applyAuthenticatedUser, showToast } from "../state.js";
import { escapeHtml } from "../components.js";

function renderAuthVisual(quoteTitle, quoteText) {
  return `
    <div class="auth-visual">
      <div>
        <div class="brand-wordmark">SEPHORA</div>
        <p style="font-size:0.86rem;color:var(--cocoa-75);margin-top:0.25rem;">Care That Feels Like You.</p>
      </div>
      <div class="auth-visual-media">
        <img
          src="assets/images/login-skincare.jpg"
          alt="SEPHORA Soothing Moisturizer skincare photograph"
          class="auth-visual-img"
          width="1000"
          height="1000"
        />
      </div>
      <div>
        <h3 style="margin-bottom:0.4rem;">${quoteTitle}</h3>
        <p style="margin:0;font-size:0.9rem;">${quoteText}</p>
      </div>
    </div>
  `;
}

function attachPasswordToggles(rootEl) {
  rootEl.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-toggle-pw");
      const input = rootEl.querySelector(`#${targetId}`);
      if (!input) return;
      const isHidden = input.type === "password";
      input.type = isHidden ? "text" : "password";
      btn.textContent = isHidden ? "Hide" : "Show";
      btn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
    });
  });
}

function isValidEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

export function renderLoginPage(container) {
  container.innerHTML = `
    <section class="auth-wrapper" aria-label="Login page">
      ${renderAuthVisual(
        "A calmer way to discover skincare.",
        "Sign in to access your saved moisturisers, skin profile, and personalised recommendations."
      )}
      <div class="auth-form-pane">
        <span class="eyebrow">Member Access</span>
        <h1>Welcome Back!</h1>
        <p>Your skincare journey is waiting for you.</p>

        <form id="login-form" novalidate>
          <div class="form-group">
            <label class="form-label" for="login-email">Email address</label>
            <input class="form-control" id="login-email" type="email" autocomplete="email" placeholder="you@example.com" required />
            <div class="field-error" id="login-email-err"></div>
          </div>

          <div class="form-group">
            <label class="form-label" for="login-password">Password</label>
            <div class="input-wrap">
              <input class="form-control" id="login-password" type="password" autocomplete="current-password" placeholder="Enter your password" required />
              <button type="button" class="password-toggle" data-toggle-pw="login-password" aria-label="Show password">Show</button>
            </div>
            <div class="field-error" id="login-password-err"></div>
          </div>

          <div class="form-row-between">
            <label class="checkbox-label">
              <input type="checkbox" id="login-remember" />
              <span>Remember me</span>
            </label>
            <a href="#/forgot-password" style="color:var(--rose-deep);font-weight:600;">Forgot password?</a>
          </div>

          <div id="login-status"></div>

          <button type="submit" class="btn btn-primary btn-block" id="login-submit-btn">Login</button>
        </form>

        <p style="text-align:center;margin-top:1.35rem;font-size:0.9rem;">
          New to SEPHORA? <a href="#/signup" style="color:var(--rose-deep);font-weight:700;">Create an account</a>
        </p>
      </div>
    </section>
  `;

  attachPasswordToggles(container);

  const form = document.getElementById("login-form");
  const submitBtn = document.getElementById("login-submit-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = document.getElementById("login-email").value.trim();
    const password = document.getElementById("login-password").value;
    const rememberMe = document.getElementById("login-remember").checked;
    const emailErr = document.getElementById("login-email-err");
    const pwErr = document.getElementById("login-password-err");
    const statusEl = document.getElementById("login-status");

    emailErr.textContent = "";
    pwErr.textContent = "";
    statusEl.innerHTML = "";

    let valid = true;
    if (!email || !isValidEmail(email)) {
      emailErr.textContent = "Please enter a valid email address.";
      valid = false;
    }
    if (!password) {
      pwErr.textContent = "Please enter your password.";
      valid = false;
    }
    if (!valid) return;

    submitBtn.disabled = true;
    submitBtn.textContent = "Signing In...";
    try {
      const resp = await api.login({ email, password, remember_me: rememberMe });
      await applyAuthenticatedUser(resp.user);
      statusEl.innerHTML = `
        <div class="notice-banner success" role="status">
          Welcome back, ${escapeHtml(resp.user.full_name)}! Redirecting you to your skincare profile...
        </div>
      `;
      showToast(`Signed in as ${resp.user.full_name}`);
      window.setTimeout(() => {
        window.location.hash = "#/quiz";
      }, 450);
    } catch (err) {
      statusEl.innerHTML = `<div class="field-error" role="alert" style="margin-bottom:0.85rem;">${escapeHtml(err.message)}</div>`;
      showToast(err.message);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Login";
    }
  });
}

export function renderSignupPage(container) {
  container.innerHTML = `
    <section class="auth-wrapper" aria-label="Sign up page">
      ${renderAuthVisual(
        "Skincare tailored to your rhythm.",
        "Create an account to save favourite moisturisers and keep your personal skin profile ready anytime."
      )}
      <div class="auth-form-pane">
        <span class="eyebrow">Create Account</span>
        <h1>Let's Get to Know You.</h1>
        <p>Create your account and start discovering skincare that feels like you.</p>

        <form id="signup-form" novalidate>
          <div class="form-group">
            <label class="form-label" for="signup-name">Full name</label>
            <input class="form-control" id="signup-name" type="text" autocomplete="name" placeholder="Alex Rivera" required />
            <div class="field-error" id="signup-name-err"></div>
          </div>

          <div class="form-group">
            <label class="form-label" for="signup-email">Email address</label>
            <input class="form-control" id="signup-email" type="email" autocomplete="email" placeholder="you@example.com" required />
            <div class="field-error" id="signup-email-err"></div>
          </div>

          <div class="form-group">
            <label class="form-label" for="signup-password">Password</label>
            <div class="input-wrap">
              <input class="form-control" id="signup-password" type="password" autocomplete="new-password" placeholder="At least 8 characters" required />
              <button type="button" class="password-toggle" data-toggle-pw="signup-password" aria-label="Show password">Show</button>
            </div>
            <div class="field-error" id="signup-password-err"></div>
          </div>

          <div class="form-group">
            <label class="form-label" for="signup-confirm">Confirm password</label>
            <div class="input-wrap">
              <input class="form-control" id="signup-confirm" type="password" autocomplete="new-password" placeholder="Re-enter password" required />
              <button type="button" class="password-toggle" data-toggle-pw="signup-confirm" aria-label="Show confirm password">Show</button>
            </div>
            <div class="field-error" id="signup-confirm-err"></div>
          </div>

          <div class="form-group">
            <label class="checkbox-label">
              <input type="checkbox" id="signup-terms" />
              <span>I agree to the terms and conditions and understand recommendations are for informational skincare discovery.</span>
            </label>
            <div class="field-error" id="signup-terms-err"></div>
          </div>

          <div id="signup-status"></div>

          <button type="submit" class="btn btn-primary btn-block" id="signup-submit-btn">Create Account</button>
        </form>

        <p style="text-align:center;margin-top:1.35rem;font-size:0.9rem;">
          Already have an account? <a href="#/login" style="color:var(--rose-deep);font-weight:700;">Login</a>
        </p>
      </div>
    </section>
  `;

  attachPasswordToggles(container);

  const form = document.getElementById("signup-form");
  const submitBtn = document.getElementById("signup-submit-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = document.getElementById("signup-name").value.trim();
    const email = document.getElementById("signup-email").value.trim();
    const pw = document.getElementById("signup-password").value;
    const confirm = document.getElementById("signup-confirm").value;
    const terms = document.getElementById("signup-terms").checked;

    const nameErr = document.getElementById("signup-name-err");
    const emailErr = document.getElementById("signup-email-err");
    const pwErr = document.getElementById("signup-password-err");
    const confirmErr = document.getElementById("signup-confirm-err");
    const termsErr = document.getElementById("signup-terms-err");
    const statusEl = document.getElementById("signup-status");

    [nameErr, emailErr, pwErr, confirmErr, termsErr].forEach((el) => (el.textContent = ""));
    statusEl.innerHTML = "";

    let valid = true;
    if (name.length < 2) {
      nameErr.textContent = "Please enter your full name.";
      valid = false;
    }
    if (!email || !isValidEmail(email)) {
      emailErr.textContent = "Please enter a valid email address.";
      valid = false;
    }
    if (pw.length < 8) {
      pwErr.textContent = "Password must be at least 8 characters long.";
      valid = false;
    }
    if (pw !== confirm) {
      confirmErr.textContent = "Passwords do not match.";
      valid = false;
    }
    if (!terms) {
      termsErr.textContent = "Please accept the terms and conditions to continue.";
      valid = false;
    }
    if (!valid) return;

    submitBtn.disabled = true;
    submitBtn.textContent = "Creating Account...";
    try {
      const resp = await api.register({
        full_name: name,
        email,
        password: pw,
        confirm_password: confirm,
        terms_accepted: terms,
      });
      await applyAuthenticatedUser(resp.user);
      statusEl.innerHTML = `
        <div class="notice-banner success" role="status">
          Account created for ${escapeHtml(resp.user.full_name)}! Redirecting to your skin profile...
        </div>
      `;
      showToast(`Welcome, ${resp.user.full_name}!`);
      window.setTimeout(() => {
        window.location.hash = "#/quiz";
      }, 450);
    } catch (err) {
      statusEl.innerHTML = `<div class="field-error" role="alert" style="margin-bottom:0.85rem;">${escapeHtml(err.message)}</div>`;
      showToast(err.message);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Create Account";
    }
  });
}

export function renderForgotPasswordPage(container) {
  container.innerHTML = `
    <section class="auth-wrapper" aria-label="Forgot password page">
      ${renderAuthVisual(
        "Need a fresh start?",
        "Enter the email associated with your account to check your recovery options."
      )}
      <div class="auth-form-pane">
        <span class="eyebrow">Account Recovery</span>
        <h1>Reset Your Password</h1>
        <p>Enter your email address and we will guide you through resetting your password.</p>

        <form id="forgot-form" novalidate>
          <div class="form-group">
            <label class="form-label" for="forgot-email">Email address</label>
            <input class="form-control" id="forgot-email" type="email" autocomplete="email" placeholder="you@example.com" required />
            <div class="field-error" id="forgot-email-err"></div>
          </div>

          <div id="forgot-status"></div>

          <button type="submit" class="btn btn-primary btn-block">Send Reset Instructions</button>
        </form>

        <p style="text-align:center;margin-top:1.35rem;font-size:0.9rem;">
          Remembered your password? <a href="#/login" style="color:var(--rose-deep);font-weight:700;">Back to Login</a>
        </p>
      </div>
    </section>
  `;

  const form = document.getElementById("forgot-form");
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const email = document.getElementById("forgot-email").value.trim();
    const errEl = document.getElementById("forgot-email-err");
    const statusEl = document.getElementById("forgot-status");
    errEl.textContent = "";
    statusEl.innerHTML = "";

    if (!email || !isValidEmail(email)) {
      errEl.textContent = "Please enter a valid email address.";
      return;
    }

    statusEl.innerHTML = `
      <div class="notice-banner" role="status">
        Automated email delivery is not configured in local SQLite mode. Please contact your administrator or register a new account if needed.
      </div>
    `;
    showToast("Email format validated.");
  });
}
