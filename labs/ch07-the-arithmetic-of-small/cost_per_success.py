"""Chapter 7: cost per successful task for an owned GPU box versus a metered API.

All prices are illustrative assumptions in USD (Nov 2026); replace them with your own quotes.
"""
HOURS_PER_YEAR = 24 * 365

# Owned box: one consumer-GPU server
box_price, life_years, hosting_per_hour, watts, kwh_price = 3500.0, 3, 0.05, 450, 0.30
tokens_per_request = 1200 + 250            # prompt + answer
box_tokens_per_s = 1500                    # aggregate, batched (Lab 7-style measurement)
success_local = 0.86

# Metered API (mid-size hosted model)
api_in, api_out = 0.40 / 1e6, 1.60 / 1e6   # $ per token
success_api = 0.93

fixed_per_hour = box_price / (life_years * HOURS_PER_YEAR) + hosting_per_hour
energy_per_hour = watts / 1000 * kwh_price
capacity_per_hour = box_tokens_per_s * 3600 / tokens_per_request
api_per_request = 1200 * api_in + 250 * api_out

print(f"box capacity: {capacity_per_hour:,.0f} requests/hour; fixed ${fixed_per_hour:.3f}/h, energy ${energy_per_hour:.3f}/h at full load")
print(f"API: ${api_per_request * 1000:.2f} per 1,000 requests\n")
print(f"{'requests/hour':>13} {'utilisation':>11} {'box $/success':>14} {'API $/success':>14}")
for rph in [10, 100, 500, 1000, 3000]:
    util = min(1.0, rph / capacity_per_hour)
    idle_watts_share = 0.3 + 0.7 * util     # a box draws ~30% of full power when idle
    box_cost = (fixed_per_hour + energy_per_hour * idle_watts_share) / rph
    print(f"{rph:>13,} {util:>10.1%} {box_cost / success_local:>14.5f} {api_per_request / success_api:>14.5f}")
