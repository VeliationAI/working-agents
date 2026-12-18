# FurFund — Score rescue profiles, convert sponsors, fund shelters

## Problem
Shelters and rescuers spend their energy on care, not conversion. A lonely “Donate Now” button rarely moves money. **FurFund** is a working digital fundraising system: classical ML scores which rescue profiles are sponsor-ready, then turns that score into a campaign page, simulated checkout, a premium Boost Pack, and a community challenge that underwrites micro-gifts.

## Who pays — and how money reaches shelters
1. **Donors** give simulated $5 / $10 / $25 on a campaign page. **100%** posts to that pet’s shelter funding ledger.
2. **Pet owners / rescuers** can buy a simulated **Boost Pack ($2.99)**. **80%** goes to the pet campaign; **20%** is a documented platform fee.
3. **Sponsors** underwrite the **Daily Paw Challenge** at **$0.10 per verified correct answer**, credited to a community shelter pool.

All payment hooks are **sandbox / simulated** so judges can test checkout with no real charges. No physical merchandise or logistics.

## Data & modeling (no live PetFinder scraping)
Starter datasets only:
- **Pawpularity** (n=9,912): 12 photo-composition flags → **appeal** regressor (shareability / engagement proxy).
- **Adoption Prediction** (n=14,993): tabular + description/name length features → **urgency** model on AdoptionSpeed.

**Fundability Score (0–100)** = `0.35 × appeal_norm + 0.65 × urgency_norm`

Urgency is weighted higher because 5-fold CV shows a clearer lift there. Photo flags still power **actionable tips** (show the face, reduce blur, add photos, strengthen the story).

### Honest 5-fold validation
| Task | Metric | Model | Baseline |
|---|---|---|---|
| Appeal | OOF RMSE | LightGBM **20.71** | Mean baseline **20.59** |
| Appeal | OOF corr | **~0.02** | — |
| Urgency | OOF accuracy | LightGBM **0.406** | Majority **0.280** |
| Urgency | OOF MAE | LightGBM **0.94** | Majority **1.48** |

Appeal from binary flags alone is weak — we report that openly instead of inflating a glossy metric. Production serves **distilled linear JSON scorers** (near-zero CPU cost). LightGBM is trained offline for comparison and tip importances (top urgency drivers include description length, age, photo count, and name length).

## Product (what judges can click)
Live demo: https://furfund.onrender.com
1. Score a fresh profile or load a demo pet from starter data.
2. See Fundability, tips, and an auto caption.
3. Simulate donate / Boost Pack and watch the ledger update (100% donate / 80% boost to shelter).
4. Play the Daily Paw Challenge with **bot safeguards** (rate limit + minimum answer time).

## Operating cost & margin (per ~1,000 active users / month)
| Item | Estimate |
|---|---|
| Hosting (Render free / small web) | ~$0 |
| Inference (classical CPU JSON scorer) | ≪ $0.05 |
| Paid LLM APIs | **$0** |
| Conservative raise | 20 Boost Packs × $2.99 × 80% + 50 × $10 donations ≈ **$548** to shelters |

Unit economics stay positive even at low conversion because inference is essentially free.

## Limitations
- Simulated payments only.
- In-memory ledger resets on redeploy (demo).
- Flag-only appeal is limited without image pixels; a natural next step is free on-device vision.

## Links for judges
- **Live demo:** https://furfund.onrender.com
- **GitHub:** https://github.com/VeliationAI/furfund
- **Public notebook (COMPLETE):** https://www.kaggle.com/code/akhilchintu987/furfund-petfinder-ai-fur-good-validation
