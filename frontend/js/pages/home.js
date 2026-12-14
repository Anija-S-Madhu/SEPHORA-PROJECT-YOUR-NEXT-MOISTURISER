/**
 * Homepage: Hero Product Showcase, How It Works, Discover Match, Ingredient Discovery, Why SEPHORA, Final CTA.
 */

import { api } from "../api.js";
import { escapeHtml } from "../components.js";

const FEATURED_INGREDIENTS = [
  {
    name: "Hyaluronic Acid (Sodium Hyaluronate)",
    matchKey: "sodium hyaluronate",
    role: "Humectant",
    note: "Commonly used in moisturisers to help attract and retain surface moisture.",
  },
  {
    name: "Niacinamide",
    matchKey: "niacinamide",
    role: "Formulation Favourite",
    note: "A popular vitamin B3 ingredient featured across balanced and lightweight moisturisers.",
  },
  {
    name: "Ceramides (Ceramide NP)",
    matchKey: "ceramide np",
    role: "Barrier Lipid",
    note: "Frequently included in rich creams and lotions for barrier-supporting formulas.",
  },
  {
    name: "Glycerin",
    matchKey: "glycerin",
    role: "Classic Humectant",
    note: "One of the most widely used hydrating base ingredients across our moisturiser catalog.",
  },
];

export function renderHomePage(container) {
  container.innerHTML = `
    <!-- Immersive 3D Hero -->
    <section class="hero-section">
      <div class="hero-bg-orbs" aria-hidden="true">
        <div class="orb orb-1"></div>
        <div class="orb orb-2"></div>
      </div>
      <div class="container hero-grid">
        <div class="hero-copy">
          <p class="hero-eyebrow">A LITTLE CARE, A LOT MORE YOU.</p>
          <h1 class="hero-title">Care That Feels Like You.</h1>
          <p class="hero-subtitle">
            Discover moisturisers that match your skin, favourite ingredients and budget.
            Find a skincare match that feels just right.
          </p>
          <div class="hero-cta-group">
            <a href="#/quiz" class="btn btn-primary">Find My Match</a>
            <a href="#/discover" class="btn btn-outline">Explore Products</a>
          </div>
          <div class="hero-trust-strip" aria-label="Dataset summary">
            <div class="trust-stat">
              <strong>404</strong>
              <span>Facial Moisturisers</span>
            </div>
            <div class="trust-stat">
              <strong>214,942</strong>
              <span>Verified Customer Reviews</span>
            </div>
            <div class="trust-stat">
              <strong>2,574</strong>
              <span>Normalised Ingredients</span>
            </div>
          </div>
        </div>

        <div class="hero-media-stage" aria-label="SEPHORA skincare moisturiser collection photograph">
          <div class="hero-media-aura" aria-hidden="true"></div>
          <div class="hero-photo-frame">
            <img
              src="assets/images/hero-sephora.jpg"
              alt="SEPHORA Lift and Firm skincare collection featuring plumping day cream, smoothing eye cream, booster serum, and recovery night oil"
              class="hero-photo"
              width="1024"
              height="561"
            />
          </div>
          <div class="hero-3d-badge hero-badge-top">
            <strong>Skin-Aware Matching</strong>
            <span>Dry · Oily · Combination · Normal</span>
          </div>
          <div class="hero-3d-badge hero-badge-bottom">
            <strong>Ingredient Filtering</strong>
            <span>Include what you love, skip what you don't</span>
          </div>
        </div>
      </div>
    </section>

    <!-- How It Works -->
    <section class="section section-white" id="how-it-works-section">
      <div class="container">
        <div class="section-header reveal">
          <span class="eyebrow">Simple, Guided Discovery</span>
          <h2>How It Works</h2>
          <p>Three gentle steps to narrow 404 moisturisers down to the options that truly fit your preferences.</p>
        </div>

        <div class="cards-grid-3">
          <article class="feature-card reveal">
            <div class="step-badge">1</div>
            <div class="card-illustration" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                <circle cx="12" cy="8" r="4"></circle>
                <path d="M5 20c1.5-4 12.5-4 14 0"></path>
              </svg>
            </div>
            <h3>Tell Us About Your Skin.</h3>
            <p>Choose your skin type—Dry, Oily, Combination, or Normal—and set a comfortable budget in INR.</p>
          </article>

          <article class="feature-card reveal">
            <div class="step-badge">2</div>
            <div class="card-illustration" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                <path d="M12 3c3 4.5 6 7.5 6 11a6 6 0 1 1-12 0c0-3.5 3-6.5 6-11z"></path>
              </svg>
            </div>
            <h3>Choose What Your Skin Loves.</h3>
            <p>Pick favourite ingredients like Hyaluronic Acid or Niacinamide, exclude ingredients you prefer to avoid, and optionally share moisturisers you already like.</p>
          </article>

          <article class="feature-card reveal">
            <div class="step-badge">3</div>
            <div class="card-illustration" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                <path d="M12 2l2.6 6.2L21 9l-4.8 4.4L17.4 20 12 16.6 6.6 20l1.2-6.6L3 9l6.4-.8z"></path>
              </svg>
            </div>
            <h3>Find Your Perfect Match.</h3>
            <p>Explore personalised recommendations ranked by ingredient similarity, customer ratings, review sentiment, and your selected preferences.</p>
          </article>
        </div>
      </div>
    </section>

    <!-- Discover Your Perfect Match -->
    <section class="section">
      <div class="container">
        <div class="section-header reveal">
          <span class="eyebrow">Thoughtful Personalisation</span>
          <h2>Discover Your Perfect Match</h2>
          <p>
            Our recommendation engine looks beyond popularity alone, balancing formulation similarity with verified customer feedback across every price range.
          </p>
        </div>
        <div class="cards-grid-3">
          <div class="feature-card reveal">
            <h3>Skin Type & Comfort</h3>
            <p>Separates explicit Sephora suitability badges from historical customer-reported satisfaction across Dry, Oily, Combination, and Normal skin.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Ingredients & Budget</h3>
            <p>Matches normalised INCI ingredient lists, enforces avoided-ingredient exclusions honestly, and keeps every suggestion inside your INR budget.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Ratings, Reviews & History</h3>
            <p>Uses Bayesian-smoothed ratings, recommendation rates, review sentiment, and any moisturisers you already love to tailor your ranking.</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Ingredient Discovery -->
    <section class="section section-blush">
      <div class="container">
        <div class="section-header reveal">
          <span class="eyebrow">Real Dataset Formulations</span>
          <h2>Ingredient Discovery</h2>
          <p>Explore key ingredients actually found across our 404 Sephora facial moisturisers—and jump straight into matching formulas.</p>
        </div>
        <div class="cards-grid-4" id="home-ingredients-grid">
          ${FEATURED_INGREDIENTS.map(
            (ing) => `
              <article class="ingredient-card reveal">
                <span class="ingredient-pill">${escapeHtml(ing.role)}</span>
                <h3>${escapeHtml(ing.name)}</h3>
                <p style="font-size:0.88rem;">${escapeHtml(ing.note)}</p>
                <span class="monograph-id" data-ing-count="${escapeHtml(ing.matchKey)}">Loading catalog count...</span>
              </article>
            `
          ).join("")}
        </div>
        <div style="text-align:center;margin-top:2rem;">
          <a href="#/quiz" class="btn btn-primary">Select Your Ingredients</a>
        </div>
      </div>
    </section>

    <!-- Why SEPHORA -->
    <section class="section section-white">
      <div class="container">
        <div class="section-header reveal">
          <span class="eyebrow">Built On Transparency</span>
          <h2>Why SEPHORA?</h2>
          <p>Welcoming, honest skincare discovery grounded in real product formulations and customer reviews.</p>
        </div>
        <div class="cards-grid-3">
          <div class="feature-card reveal">
            <h3>Personalised Recommendations</h3>
            <p>Tailored differently for first-time visitors and returning shoppers with liked product history.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Skin-Type-Aware Discovery</h3>
            <p>Supports Dry, Oily, Combination, and Normal skin without ever fabricating missing suitability data.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Ingredient Preferences</h3>
            <p>Search 2,574 normalised ingredients to highlight actives you enjoy and filter out ingredients you avoid.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Avoided Ingredient Filtering</h3>
            <p>Products with missing ingredient lists are conservatively excluded when you specify ingredients to avoid.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Customer Review Analysis</h3>
            <p>Aggregates over 214,000 cleaned reviews using smoothed ratings, recommendation rates, and sentiment.</p>
          </div>
          <div class="feature-card reveal">
            <h3>Budget-Friendly Discovery</h3>
            <p>Explore moisturisers from ₹679 to ₹34,000 (estimated from USD) with strict budget boundaries.</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Final CTA -->
    <section class="section">
      <div class="container">
        <div class="cta-banner reveal">
          <span class="eyebrow">Personalised Skincare</span>
          <h2>Ready to Find Your Skincare Match?</h2>
          <p style="max-width:520px;margin:0 auto 1.65rem;">
            Your skin is unique. Your skincare choices can be too.
          </p>
          <a href="#/quiz" class="btn btn-primary">Let's Find Your Match</a>
        </div>
      </div>
    </section>
  `;

  // Hydrate real ingredient counts from GET /api/filters
  api
    .getFilters()
    .then((data) => {
      const topIngs = data.top_ingredients || [];
      container.querySelectorAll("[data-ing-count]").forEach((el) => {
        const key = el.getAttribute("data-ing-count");
        const found = topIngs.find((item) => item.ingredient_name.toLowerCase() === key);
        if (found) {
          el.textContent = `Present in ${found.product_count} moisturisers (${found.product_share_pct}%)`;
        } else {
          el.textContent = "Available across catalog";
        }
      });
    })
    .catch(() => {
      container.querySelectorAll("[data-ing-count]").forEach((el) => {
        el.textContent = "Available in moisturiser catalog";
      });
    });
}
