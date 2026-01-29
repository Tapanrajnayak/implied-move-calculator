# implied-move-calculator

Batch calculator for options-implied 1-day price moves using ATM straddle pricing. Fetches live data via yfinance, scales to 1-day using sqrt(time), and compares against historical realized volatility.

## Install

```bash
pip install yfinance pandas numpy
```

## Usage

### CLI

```bash
python implied_move_calculator.py
```

Runs against a default ticker list (MSFT, GOOGL, META, NOW, BA, ADP). Edit the `__main__` block to customize.

### Python API

```python
from implied_move_calculator import bulk_implied_moves

results = bulk_implied_moves(['AAPL', 'MSFT', 'GOOGL', 'AMZN'])
print(results)  # pandas DataFrame

results.to_csv('implied_moves.csv', index=False)
```

### Output Columns

| Column | Description |
|--------|-------------|
| `ticker` | Stock symbol |
| `spot` | Current price |
| `expiry` | Nearest option expiration |
| `dte` | Days to expiry |
| `straddle_mid` | ATM straddle mid-price |
| `implied_move_pct_to_expiry` | Implied move to expiration |
| `implied_move_pct_1d` | 1-day scaled implied move |
| `avg_signed_1d_pct` | Historical avg daily return (signed) |
| `avg_abs_1d_pct` | Historical avg daily return (absolute) |
| `std_1d_pct` | Historical daily return std dev |

## How It Works

1. Fetches spot price and nearest option expiration via yfinance
2. Selects liquid ATM strike by volume/open interest scoring
3. Computes ATM straddle mid-price
4. Scales to 1-day: `implied_move / sqrt(days_to_expiry)`
5. Computes 60-day historical daily return statistics
6. Processes multiple tickers concurrently via ThreadPoolExecutor

## Limitations

- Relies on Yahoo Finance (free, occasionally spotty)
- sqrt(time) scaling assumes normal distribution
- No dividend adjustment

## License

MIT
