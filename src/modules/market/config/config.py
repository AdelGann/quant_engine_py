"""Constantes del módulo Market."""

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_EXCHANGE_INFO_URL = "https://api.binance.com/api/v3/exchangeInfo"
BINANCE_TICKER_URL = "https://api.binance.com/api/v3/ticker/24hr"
BINANCE_PRICE_URL = "https://api.binance.com/api/v3/ticker/price"
BINANCE_FUTURES_TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/24hr"

# Acciones, ETFs y futuros tradicionales (no cripto) para el tab "Activos"
STOCK_ASSETS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX", "AMD", "JPM",
    "V", "MA", "WMT", "KO", "DIS", "NKE", "BA", "SPY", "QQQ", "DIA",
    "ES=F", "NQ=F", "YM=F", "GC=F", "CL=F", "SI=F", "EURUSD=X", "GBPUSD=X",
]

# Caché en memoria para no golpear yfinance en cada request (5 min)
_stocks_cache = {"data": None, "ts": 0}
