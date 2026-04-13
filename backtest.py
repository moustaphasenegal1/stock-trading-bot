import pandas as pd
import numpy as np
from data_fetcher import DataFetcher
from trading_bot import TradingBot

class Backtester:
    """
    Backtesting framework for evaluating trading strategies on historical data.
    """
    
    def __init__(self, ticker, start_date, end_date, initial_balance=10000):
        """
        Initialize backtester.
        
        Args:
            ticker (str): Stock ticker symbol
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            initial_balance (float): Initial account balance for backtest
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.initial_balance = initial_balance
        self.bot = TradingBot(ticker, initial_balance)
        self.data = None
        self.results = None
    
    def run_backtest(self):
        """
        Run the backtest on historical data.
        
        Returns:
            dict: Backtest results and metrics
        """
        # Fetch historical data
        fetcher = DataFetcher(self.ticker)
        self.data = fetcher.get_data_for_date_range(self.start_date, self.end_date)
        
        if self.data is None:
            return None
        
        # Run trading bot backtest
        self.results = self.bot.backtest(self.data)
        
        return self.results
    
    def calculate_metrics(self):
        """
        Calculate performance metrics from backtest results.
        
        Returns:
            dict: Performance metrics
        """
        if self.results is None:
            return None
        
        trades = self.results['Trades']
        final_balance = self.results['Account_Balance']
        
        # Calculate returns
        total_return = final_balance - self.initial_balance
        return_percentage = (total_return / self.initial_balance) * 100
        
        # Calculate win rate
        winning_trades = [t for t in trades if t.get('Profit_Loss', 0) > 0]
        losing_trades = [t for t in trades if t.get('Profit_Loss', 0) < 0]
        
        win_rate = len(winning_trades) / len(trades) * 100 if trades else 0
        
        # Calculate average win/loss
        avg_win = np.mean([t.get('Profit_Loss', 0) for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.get('Profit_Loss', 0) for t in losing_trades]) if losing_trades else 0
        
        # Calculate Sharpe Ratio (simplified)
        returns = [t.get('Profit_Loss', 0) for t in trades if t.get('Profit_Loss') is not None]
        if len(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) if np.std(returns) != 0 else 0
        else:
            sharpe_ratio = 0
        
        # Calculate max drawdown
        cumulative_returns = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = np.min(drawdown) * 100 if len(drawdown) > 0 else 0
        
        metrics = {
            'Initial_Balance': self.initial_balance,
            'Final_Balance': final_balance,
            'Total_Return': total_return,
            'Return_Percentage': return_percentage,
            'Total_Trades': len(trades),
            'Winning_Trades': len(winning_trades),
            'Losing_Trades': len(losing_trades),
            'Win_Rate': win_rate,
            'Average_Win': avg_win,
            'Average_Loss': avg_loss,
            'Sharpe_Ratio': sharpe_ratio,
            'Max_Drawdown': max_drawdown
        }
        
        return metrics
    
    def print_results(self):
        """
        Print backtest results and metrics in a formatted manner.
        """
        metrics = self.calculate_metrics()
        
        if metrics is None:
            print("No results to display.")
            return
        
        print("\n" + "="*50)
        print(f"Backtest Results for {self.ticker}")
        print("="*50)
        print(f"Period: {self.start_date} to {self.end_date}")
        print(f"Initial Balance: ${metrics['Initial_Balance']:,.2f}")
        print(f"Final Balance: ${metrics['Final_Balance']:,.2f}")
        print(f"Total Return: ${metrics['Total_Return']:,.2f} ({metrics['Return_Percentage']:.2f}%)")
        print(f"\nTotal Trades: {metrics['Total_Trades']}")
        print(f"Winning Trades: {metrics['Winning_Trades']}")
        print(f"Losing Trades: {metrics['Losing_Trades']}")
        print(f"Win Rate: {metrics['Win_Rate']:.2f}%")
        print(f"Average Win: ${metrics['Average_Win']:,.2f}")
        print(f"Average Loss: ${metrics['Average_Loss']:,.2f}")
        print(f"Sharpe Ratio: {metrics['Sharpe_Ratio']:.2f}")
        print(f"Max Drawdown: {metrics['Max_Drawdown']:.2f}%")
        print("="*50 + "\n")
    
    def export_results(self, filename='backtest_results.csv'):
        """
        Export backtest results to CSV file.
        
        Args:
            filename (str): Output filename
        """
        if self.results is None:
            return
        
        df = pd.DataFrame(self.results['Trades'])
        df.to_csv(filename, index=False)
        print(f"Results exported to {filename}")

# Example usage:
# backtester = Backtester('AAPL', '2022-01-01', '2023-01-01', initial_balance=10000)
# backtester.run_backtest()
# backtester.print_results()
# backtester.export_results()