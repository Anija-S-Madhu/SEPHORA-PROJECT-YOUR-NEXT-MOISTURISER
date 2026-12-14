/**
 * About SEPHORA page (#/about) — transparent explanation of the AI/ML platform & dataset.
 */

export function renderAboutPage(container) {
  container.innerHTML = `
    <div class="container section">
      <div class="section-header">
        <span class="eyebrow">About The Platform</span>
        <h1>SEPHORA — Care That Feels Like You.</h1>
        <p>
          An AI/ML-powered personalised facial moisturiser recommendation platform designed to help you navigate hundreds of skincare choices with clarity and calm.
        </p>
      </div>

      <div class="cards-grid-2" style="margin-bottom:2rem;">
        <article class="feature-card">
          <h3>Why We Built This</h3>
          <p>
            Choosing a facial moisturiser often means comparing dozens of unfamiliar ingredient lists, conflicting marketing claims, and thousands of customer reviews.
          </p>
          <p style="margin:0;">
            Our platform organizes <strong>404 Sephora facial moisturisers</strong>, <strong>2,574 normalised ingredients</strong>, and <strong>214,942 cleaned customer reviews</strong> into a guided discovery flow tailored to your skin type, ingredient preferences, and budget.
          </p>
        </article>

        <article class="feature-card">
          <h3>How Recommendations Work</h3>
          <p>
            Our Hybrid Recommendation Engine blends content similarity with verified training-split review signals without fabricating missing data:
          </p>
          <ul style="margin:0;padding-left:1.2rem;color:var(--cocoa-75);font-size:0.93rem;">
            <li><strong>New Users:</strong> Skin-Aware Hybrid balancing preferred ingredients, explicit Sephora suitability badges, Bayesian-smoothed ratings, and customer skin-type feedback.</li>
            <li><strong>Existing Users:</strong> Validation-Tuned Hybrid using cosine similarity across TF-IDF formulations, highlights, active ingredient families, and price tiers.</li>
            <li><strong>Cold-Start Fairness:</strong> All 9 unreviewed products remain eligible through product-metadata matching.</li>
          </ul>
        </article>
      </div>

      <div class="cards-grid-3">
        <article class="feature-card">
          <h3>Machine Learning Stack</h3>
          <p>Python, Scikit-learn (TF-IDF & Cosine Similarity), Pandas, NumPy, Bayesian Rating Smoothing, and Lexicon Review Sentiment Analysis.</p>
        </article>
        <article class="feature-card">
          <h3>Backend & API</h3>
          <p>Modular Flask REST API serving startup-cached ML artifacts, strict input validation, INR budget filtering, and ingredient safety exclusions.</p>
        </article>
        <article class="feature-card">
          <h3>Honest Boundaries</h3>
          <p>Recommendations rank products from historical metadata and reviews—they do not constitute medical advice, guaranteed compatibility, or verified Indian retail pricing.</p>
        </article>
      </div>

      <div style="text-align:center;margin-top:2.5rem;">
        <a href="#/quiz" class="btn btn-primary">Try the Recommendation Studio</a>
      </div>
    </div>
  `;
}
