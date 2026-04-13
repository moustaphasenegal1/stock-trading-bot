import pandas as pd
import numpy as np

class TechnicalIndicators:
    """
    Calculate technical indicators for stock trading strategies.
    """
    
    def __init__(self, data):
        """
        Initialize with OHLCV data.
        
        Args:
            data (pd.DataFrame): DataFrame with 'Close' column
        """
        self.data = data.copy()
    
    def calculate_rsi(self, period=14):
        """
        Calculate Relative Strength Index (RSI).
        
        Args:
            period (int): RSI period (default: 14)
        
        Returns:
            pd.Series: RSI values
        """
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_sma(self, period=20):
        """
        Calculate Simple Moving Average (SMA).
        
        Args:
            period (int): SMA period (default: 20)
        
        Returns:
            pd.Series: SMA values
        """
        sma = self.data['Close'].rolling(window=period).mean()
        return sma
    
    def calculate_ema(self, period=12):
        """
        Calculate Exponential Moving Average (EMA).
        
        Args:
            period (int): EMA period (default: 12)
        
        Returns:
            pd.Series: EMA values
        """
        ema = self.data['Close'].ewm(span=period, adjust=False).mean()
        return ema
    
    def calculate_macd(self, fast=12, slow=26, signal=9):
        """
        Calculate MACD (Moving Average Convergence Divergence).
        
        Args:
            fast (int): Fast EMA period
            slow (int): Slow EMA period
            signal (int): Signal line EMA period
        
        Returns:
            tuple: (MACD line, Signal line, Histogram)
        """
        ema_fast = self.data['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = self.data['Close'].ewm(span=slow, adjust=False).mean()
        
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line
        
        return macd, signal_line, histogram
    
    def calculate_bollinger_bands(self, period=20, std_dev=2):
        """
        Calculate Bollinger Bands.
        
        Args:
            period (int): SMA period
            std_dev (int): Standard deviation multiplier
        
        Returns:
            tuple: (Upper band, Middle band, Lower band)
        """
        sma = self.data['Close'].rolling(window=period).mean()
        std = self.data['Close'].rolling(window=period).std()
        
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        
        return upper_band, sma, lower_band
    
    def get_all_indicators(self):
        """
        Calculate all indicators and return as DataFrame.
        
        Returns:
            pd.DataFrame: DataFrame with all indicators
        """
        indicators = pd.DataFrame(index=self.data.index)
        indicators['Close'] = self.data['Close']
        indicators['RSI'] = self.calculate_rsi()
        indicators['SMA_20'] = self.calculate_sma(20)
        indicators['EMA_12'] = self.calculate_ema(12)
        indicators['EMA_26'] = self.calculate_ema(26)
        
        macd, signal, histogram = self.calculate_macd()
        indicators['MACD'] = macd
        indicators['MACD_Signal'] = signal
        indicators['MACD_Histogram'] = histogram
        
        upper, middle, lower = self.calculate_bollinger_bands()
        indicators['BB_Upper'] = upper
        indicators['BB_Middle'] = middle
        indicators['BB_Lower'] = lower
        
        return indicators
