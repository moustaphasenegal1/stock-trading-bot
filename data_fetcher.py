import yfinance as yf

class DataFetcher:
    def __init__(self, ticker):
        self.ticker = ticker

    def fetch_real_time_data(self):
        stock = yf.Ticker(self.ticker)
        real_time_data = stock.history(period='1d')
        return real_time_data

    def fetch_historical_data(self, start_date, end_date):
        stock = yf.Ticker(self.ticker)
        historical_data = stock.history(start=start_date, end=end_date)
        return historical_data

# Example usage:
# data_fetcher = DataFetcher('AAPL')
# print(data_fetcher.fetch_real_time_data())
# print(data_fetcher.fetch_historical_data('2020-01-01', '2021-01-01'))
