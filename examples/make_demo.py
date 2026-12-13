"""Generate the demo datasets in examples/data (deterministic)."""

from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).parent / "data"


def churn(n: int = 3000, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["mensual", "anual", "bianual"], n, p=[0.55, 0.3, 0.15])
    monthly = np.round(rng.lognormal(4.0, 0.45, n), 2)
    tickets = rng.poisson(1.2, n)
    age = np.clip(rng.normal(42, 13, n), 18, 90).round()
    last_login = np.round(rng.exponential(12, n))
    satisfaction = rng.integers(1, 6, n).astype(float)
    region = rng.choice(["norte", "sur", "este", "oeste", "centro"], n)
    payment = rng.choice(["tarjeta", "transferencia", "efectivo", "debito_auto"], n)
    signup = np.datetime64("2019-01-01") + rng.integers(0, 365 * 5, n).astype("timedelta64[D]")
    logit = (-1.3 + 1.4 * (contract == "mensual") - 0.035 * tenure + 0.35 * tickets
             + 0.04 * last_login - 0.45 * (satisfaction - 3) + 0.006 * (monthly - 55)
             - 0.5 * (payment == "debito_auto"))
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    satisfaction[rng.random(n) < 0.12] = np.nan
    reasons = np.where(churned, rng.choice(["precio", "servicio", "competencia", "mudanza"], n), None)
    notes = rng.choice(["cliente pidió información sobre planes nuevos y descuentos",
                        "llamada de soporte por problemas de conexión intermitente",
                        "sin observaciones relevantes en el último periodo", ""], n)
    return pl.DataFrame({
        "customer_id": np.arange(100000, 100000 + n),
        "signup_date": signup.astype("datetime64[ms]"),
        "age": age,
        "region": region,
        "contract": contract,
        "payment_method": payment,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": np.round(monthly * tenure * rng.uniform(0.95, 1.05, n), 2),
        "support_tickets": tickets,
        "last_login_days": last_login,
        "satisfaction": satisfaction,
        "country": ["PA"] * n,
        "cancellation_reason": pl.Series([r if r is not None else None for r in reasons.tolist()], dtype=pl.String),
        "agent_notes": [f"{t} #{i}" if t else None for i, t in enumerate(notes)],
        "churned": churned.astype(int),
    })


def houses(n: int = 1500, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    area = np.round(rng.lognormal(4.6, 0.35, n))
    rooms = np.clip((area / 35 + rng.normal(0, 0.8, n)).round(), 1, 8)
    age = rng.integers(0, 60, n)
    hood = rng.choice(["centro", "costa", "suburbio", "rural"], n, p=[0.25, 0.15, 0.45, 0.15])
    mult = np.select([hood == "centro", hood == "costa", hood == "suburbio"], [1.3, 1.6, 1.0], 0.7)
    price = (1800 * area * mult - 900 * age + 6000 * rooms + rng.normal(0, 15000, n)).round(-2)
    return pl.DataFrame({"area_m2": area, "rooms": rooms, "age_years": age, "neighborhood": hood,
                         "has_pool": (rng.random(n) < 0.12 * mult).astype(int),
                         "distance_center_km": np.round(rng.gamma(2, 4, n), 1), "price": price})


def store_sales(days: int = 730, seed: int = 5) -> pl.DataFrame:
    """Daily sales of 4 stores: weekly + yearly seasonality, promotions, holidays and persistent
    (autocorrelated) demand shocks, so yesterday's sales carry real signal (lag/rolling features)."""
    from datetime import date, timedelta

    rng = np.random.default_rng(seed)
    start = date(2024, 1, 1)
    rows = []
    for store, base in (("norte", 1200.0), ("sur", 900.0), ("centro", 1600.0), ("costa", 700.0)):
        shock = 0.0
        for d in range(days):
            day = start + timedelta(days=d)
            dow = day.weekday()
            promo = int(rng.random() < 0.15)
            holiday = int((day.month, day.day) in {(1, 1), (5, 1), (9, 16), (11, 2), (12, 25)})
            temp = 22 + 8 * np.sin(2 * np.pi * (d - 100) / 365) + rng.normal(0, 2.5)
            shock = 0.85 * shock + rng.normal(0, 0.06)  # AR(1): demand regimes persist for weeks
            mult = (1 + [0.0, -0.05, -0.03, 0.02, 0.15, 0.35, 0.25][dow] + 0.12 * np.sin(2 * np.pi * d / 365)
                    + 0.25 * promo - 0.4 * holiday + shock)
            sales = max(0.0, base * mult + rng.normal(0, 40))
            rows.append({"date": day.isoformat(), "store": store, "promo": promo, "holiday": holiday,
                         "temperature": round(float(temp), 1), "sales": round(sales, 2)})
    return pl.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    churn().write_csv(OUT / "customer_churn.csv")
    houses().write_csv(OUT / "house_prices.csv")
    store_sales().write_csv(OUT / "store_sales.csv")
    print("written", list(OUT.iterdir()))
