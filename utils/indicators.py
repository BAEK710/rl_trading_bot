import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List
import talib
from numba import jit
import warnings
warnings.filterwarnings('ignore')

class TechnicalIndicators:
    """
    기술적 지표 계산 클래스
    NumPy와 TA-Lib을 활용한 고성능 계산
    """
    
    @staticmethod
    def sma(data: np.ndarray, period: int) -> np.ndarray:
        """단순 이동평균 (Simple Moving Average)"""
        return talib.SMA(data, timeperiod=period)
    
    @staticmethod
    def ema(data: np.ndarray, period: int) -> np.ndarray:
        """지수 이동평균 (Exponential Moving Average)"""
        return talib.EMA(data, timeperiod=period)
    
    @staticmethod
    def wma(data: np.ndarray, period: int) -> np.ndarray:
        """가중 이동평균 (Weighted Moving Average)"""
        return talib.WMA(data, timeperiod=period)
    
    @staticmethod
    def bollinger_bands(data: np.ndarray, period: int = 20, std_dev: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """볼린저 밴드"""
        upper, middle, lower = talib.BBANDS(data, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev)
        return upper, middle, lower
    
    @staticmethod
    def rsi(data: np.ndarray, period: int = 14) -> np.ndarray:
        """상대강도지수 (Relative Strength Index)"""
        return talib.RSI(data, timeperiod=period)
    
    @staticmethod
    def macd(data: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD (Moving Average Convergence Divergence)"""
        macd_line, signal_line, histogram = talib.MACD(data, fastperiod=fast, slowperiod=slow, signalperiod=signal)
        return macd_line, signal_line, histogram
    
    @staticmethod
    def stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray, 
                  k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """스토캐스틱 오실레이터"""
        k_percent, d_percent = talib.STOCH(high, low, close, 
                                          fastk_period=k_period, 
                                          slowk_period=d_period, 
                                          slowd_period=d_period)
        return k_percent, d_percent
    
    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """평균 참 범위 (Average True Range)"""
        return talib.ATR(high, low, close, timeperiod=period)
    
    @staticmethod
    def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """평균 방향성 지수 (Average Directional Index)"""
        return talib.ADX(high, low, close, timeperiod=period)
    
    @staticmethod
    def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """상품 채널 지수 (Commodity Channel Index)"""
        return talib.CCI(high, low, close, timeperiod=period)
    
    @staticmethod
    def williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """윌리엄스 %R"""
        return talib.WILLR(high, low, close, timeperiod=period)
    
    @staticmethod
    def obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """온 밸런스 볼륨 (On Balance Volume)"""
        return talib.OBV(close, volume)
    
    @staticmethod
    def mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, period: int = 14) -> np.ndarray:
        """자금 흐름 지수 (Money Flow Index)"""
        return talib.MFI(high, low, close, volume, timeperiod=period)


@jit(nopython=True)
def calculate_returns(prices: np.ndarray, periods: int = 1) -> np.ndarray:
    """수익률 계산 (Numba 최적화)"""
    returns = np.empty_like(prices)
    returns[:periods] = np.nan
    
    for i in range(periods, len(prices)):
        returns[i] = (prices[i] - prices[i-periods]) / prices[i-periods]
    
    return returns

@jit(nopython=True)
def calculate_volatility(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """변동성 계산 (롤링 표준편차)"""
    volatility = np.empty_like(returns)
    volatility[:window] = np.nan
    
    for i in range(window, len(returns)):
        volatility[i] = np.std(returns[i-window:i])
    
    return volatility

@jit(nopython=True)
def calculate_momentum(prices: np.ndarray, period: int = 10) -> np.ndarray:
    """모멘텀 계산"""
    momentum = np.empty_like(prices)
    momentum[:period] = np.nan
    
    for i in range(period, len(prices)):
        momentum[i] = prices[i] - prices[i-period]
    
    return momentum


class AdvancedIndicators:
    """
    고급 기술적 지표 및 커스텀 지표
    """
    
    @staticmethod
    def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """거래량 가중 평균 가격 (Volume Weighted Average Price)"""
        typical_price = (high + low + close) / 3
        vwap = np.cumsum(typical_price * volume) / np.cumsum(volume)
        return vwap
    
    @staticmethod
    def pivot_points(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Dict[str, np.ndarray]:
        """피벗 포인트"""
        pivot = (high + low + close) / 3
        
        # 지지선과 저항선
        r1 = 2 * pivot - low
        s1 = 2 * pivot - high
        r2 = pivot + (high - low)
        s2 = pivot - (high - low)
        r3 = high + 2 * (pivot - low)
        s3 = low - 2 * (high - pivot)
        
        return {
            'pivot': pivot,
            'r1': r1, 'r2': r2, 'r3': r3,
            's1': s1, 's2': s2, 's3': s3
        }
    
    @staticmethod
    def ichimoku(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Dict[str, np.ndarray]:
        """일목균형표"""
        # 전환선 (9일)
        conversion_line = (pd.Series(high).rolling(9).max() + pd.Series(low).rolling(9).min()) / 2
        
        # 기준선 (26일)  
        base_line = (pd.Series(high).rolling(26).max() + pd.Series(low).rolling(26).min()) / 2
        
        # 선행스팬 A (전환선 + 기준선) / 2를 26일 앞으로
        leading_span_a = ((conversion_line + base_line) / 2).shift(26)
        
        # 선행스팬 B (52일 최고가 + 52일 최저가) / 2를 26일 앞으로
        leading_span_b = ((pd.Series(high).rolling(52).max() + pd.Series(low).rolling(52).min()) / 2).shift(26)
        
        # 후행스팬 (종가를 26일 뒤로)
        lagging_span = pd.Series(close).shift(-26)
        
        return {
            'conversion_line': conversion_line.values,
            'base_line': base_line.values,
            'leading_span_a': leading_span_a.values,
            'leading_span_b': leading_span_b.values,
            'lagging_span': lagging_span.values
        }
    
    @staticmethod
    def heikin_ashi(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Dict[str, np.ndarray]:
        """하이킨 아시 캔들"""
        ha_close = (open_ + high + low + close) / 4
        ha_open = np.empty_like(open_)
        ha_high = np.empty_like(high)
        ha_low = np.empty_like(low)
        
        ha_open[0] = (open_[0] + close[0]) / 2
        
        for i in range(1, len(open_)):
            ha_open[i] = (ha_open[i-1] + ha_close[i-1]) / 2
            ha_high[i] = max(high[i], ha_open[i], ha_close[i])
            ha_low[i] = min(low[i], ha_open[i], ha_close[i])
        
        ha_high[0] = high[0]
        ha_low[0] = low[0]
        
        return {
            'ha_open': ha_open,
            'ha_high': ha_high,
            'ha_low': ha_low,
            'ha_close': ha_close
        }
    
    @staticmethod
    def keltner_channels(high: np.ndarray, low: np.ndarray, close: np.ndarray, 
                        period: int = 20, multiplier: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """켈트너 채널"""
        ema_close = talib.EMA(close, timeperiod=period)
        atr = talib.ATR(high, low, close, timeperiod=period)
        
        upper = ema_close + multiplier * atr
        lower = ema_close - multiplier * atr
        
        return upper, ema_close, lower
    
    @staticmethod
    def donchian_channels(high: np.ndarray, low: np.ndarray, period: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """돈치안 채널"""
        upper = pd.Series(high).rolling(period).max().values
        lower = pd.Series(low).rolling(period).min().values
        middle = (upper + lower) / 2
        
        return upper, middle, lower


class MarketStructureIndicators:
    """
    시장 구조 분석 지표
    """
    
    @staticmethod
    def support_resistance(prices: np.ndarray, window: int = 20, threshold: float = 0.02) -> Dict[str, List]:
        """지지/저항선 탐지"""
        local_maxima = []
        local_minima = []
        
        for i in range(window, len(prices) - window):
            # 지역 최고점
            if prices[i] == max(prices[i-window:i+window+1]):
                local_maxima.append((i, prices[i]))
            
            # 지역 최저점
            if prices[i] == min(prices[i-window:i+window+1]):
                local_minima.append((i, prices[i]))
        
        # 유사한 레벨 그룹화
        resistance_levels = []
        support_levels = []
        
        # 저항선
        for i, (idx1, price1) in enumerate(local_maxima):
            similar_levels = [price1]
            for j, (idx2, price2) in enumerate(local_maxima[i+1:], i+1):
                if abs(price1 - price2) / price1 < threshold:
                    similar_levels.append(price2)
            
            if len(similar_levels) >= 2:  # 최소 2번 이상 터치
                resistance_levels.append(np.mean(similar_levels))
        
        # 지지선
        for i, (idx1, price1) in enumerate(local_minima):
            similar_levels = [price1]
            for j, (idx2, price2) in enumerate(local_minima[i+1:], i+1):
                if abs(price1 - price2) / price1 < threshold:
                    similar_levels.append(price2)
            
            if len(similar_levels) >= 2:
                support_levels.append(np.mean(similar_levels))
        
        return {
            'resistance': list(set(resistance_levels)),
            'support': list(set(support_levels)),
            'local_maxima': local_maxima,
            'local_minima': local_minima
        }
    
    @staticmethod
    def trend_strength(prices: np.ndarray, period: int = 20) -> np.ndarray:
        """트렌드 강도"""
        returns = calculate_returns(prices, 1)
        trend_strength = np.empty_like(prices)
        trend_strength[:period] = np.nan
        
        for i in range(period, len(prices)):
            period_returns = returns[i-period:i]
            positive_returns = period_returns[period_returns > 0]
            negative_returns = period_returns[period_returns < 0]
            
            if len(positive_returns) > 0 and len(negative_returns) > 0:
                trend_strength[i] = np.mean(positive_returns) / abs(np.mean(negative_returns))
            else:
                trend_strength[i] = 0
        
        return trend_strength
    
    @staticmethod
    def fractal_dimension(prices: np.ndarray, period: int = 20) -> np.ndarray:
        """프랙탈 차원 (허스트 지수 기반)"""
        fd = np.empty_like(prices)
        fd[:period] = np.nan
        
        for i in range(period, len(prices)):
            price_series = prices[i-period:i]
            
            # 허스트 지수 계산
            lags = range(2, period//2)
            variability = []
            
            for lag in lags:
                tau = [np.std(price_series[i:i+lag]) for i in range(0, len(price_series)-lag, lag)]
                if len(tau) > 0:
                    variability.append(np.mean(tau))
            
            if len(variability) > 1:
                # 로그-로그 회귀의 기울기가 허스트 지수
                log_lags = np.log(lags[:len(variability)])
                log_var = np.log(variability)
                
                if len(log_lags) > 1:
                    hurst = np.polyfit(log_lags, log_var, 1)[0]
                    fd[i] = 2 - hurst  # 프랙탈 차원 = 2 - H
                else:
                    fd[i] = 1.5
            else:
                fd[i] = 1.5
        
        return fd


def create_feature_matrix(
    df: pd.DataFrame,
    include_advanced: bool = True,
    include_market_structure: bool = False
) -> pd.DataFrame:
    """
    모든 기술적 지표를 포함한 피처 매트릭스 생성
    
    Args:
        df: OHLCV 데이터프레임
        include_advanced: 고급 지표 포함 여부
        include_market_structure: 시장 구조 지표 포함 여부
    """
    features = df.copy()
    
    # 기본 지표
    ti = TechnicalIndicators()
    
    # 이동평균들
    for period in [5, 10, 20, 50]:
        features[f'sma_{period}'] = ti.sma(df['close'].values, period)
        features[f'ema_{period}'] = ti.ema(df['close'].values, period)
    
    # 볼린저 밴드
    bb_upper, bb_middle, bb_lower = ti.bollinger_bands(df['close'].values)
    features['bb_upper'] = bb_upper
    features['bb_middle'] = bb_middle
    features['bb_lower'] = bb_lower
    features['bb_width'] = (bb_upper - bb_lower) / bb_middle
    features['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower)
    
    # 오실레이터들
    features['rsi'] = ti.rsi(df['close'].values)
    macd, macd_signal, macd_hist = ti.macd(df['close'].values)
    features['macd'] = macd
    features['macd_signal'] = macd_signal
    features['macd_histogram'] = macd_hist
    
    if 'volume' in df.columns:
        features['mfi'] = ti.mfi(df['high'].values, df['low'].values, 
                                df['close'].values, df['volume'].values)
        features['obv'] = ti.obv(df['close'].values, df['volume'].values)
    
    # 변동성 지표
    features['atr'] = ti.atr(df['high'].values, df['low'].values, df['close'].values)
    features['adx'] = ti.adx(df['high'].values, df['low'].values, df['close'].values)
    
    # 가격 변화율
    for period in [1, 5, 10, 20]:
        features[f'return_{period}'] = calculate_returns(df['close'].values, period)
        features[f'momentum_{period}'] = calculate_momentum(df['close'].values, period)
    
    # 변동성 (롤링)
    returns_1d = calculate_returns(df['close'].values, 1)
    features['volatility_10'] = calculate_volatility(returns_1d, 10)
    features['volatility_20'] = calculate_volatility(returns_1d, 20)
    
    if include_advanced:
        ai = AdvancedIndicators()
        
        # VWAP
        if 'volume' in df.columns:
            features['vwap'] = ai.vwap(df['high'].values, df['low'].values, 
                                      df['close'].values, df['volume'].values)
        
        # 켈트너 채널
        kc_upper, kc_middle, kc_lower = ai.keltner_channels(
            df['high'].values, df['low'].values, df['close'].values
        )
        features['kc_upper'] = kc_upper
        features['kc_middle'] = kc_middle
        features['kc_lower'] = kc_lower
        features['kc_position'] = (df['close'] - kc_lower) / (kc_upper - kc_lower)
        
        # 돈치안 채널
        dc_upper, dc_middle, dc_lower = ai.donchian_channels(
            df['high'].values, df['low'].values
        )
        features['dc_upper'] = dc_upper
        features['dc_middle'] = dc_middle
        features['dc_lower'] = dc_lower
        
        # 일목균형표
        ichimoku = ai.ichimoku(df['high'].values, df['low'].values, df['close'].values)
        for key, values in ichimoku.items():
            features[f'ichimoku_{key}'] = values
        
        # 하이킨 아시
        ha = ai.heikin_ashi(df['open'].values, df['high'].values, 
                           df['low'].values, df['close'].values)
        for key, values in ha.items():
            features[key] = values
    
    if include_market_structure:
        msi = MarketStructureIndicators()
        
        # 트렌드 강도
        features['trend_strength'] = msi.trend_strength(df['close'].values)
        
        # 프랙탈 차원
        features['fractal_dimension'] = msi.fractal_dimension(df['close'].values)
    
    # 결측값 제거
    features = features.dropna()
    
    return features


class RealTimeIndicators:
    """
    실시간 지표 계산을 위한 스트리밍 지표 클래스
    메모리 효율적이고 빠른 업데이트 지원
    """
    
    def __init__(self, max_periods: int = 200):
        self.max_periods = max_periods
        self.reset()
    
    def reset(self):
        """상태 초기화"""
        self.prices = []
        self.volumes = []
        self.highs = []
        self.lows = []
        self.opens = []
        
        # 캐시된 지표들
        self.cached_indicators = {}
        self.last_update = -1
    
    def update(self, open_price: float, high: float, low: float, close: float, volume: float = 0):
        """새로운 데이터로 업데이트"""
        self.opens.append(open_price)
        self.highs.append(high)
        self.lows.append(low)
        self.prices.append(close)
        self.volumes.append(volume)
        
        # 최대 기간을 초과하면 오래된 데이터 제거
        if len(self.prices) > self.max_periods:
            self.opens.pop(0)
            self.highs.pop(0)
            self.lows.pop(0)
            self.prices.pop(0)
            self.volumes.pop(0)
        
        self.last_update = len(self.prices) - 1
        
        # 캐시 무효화
        self.cached_indicators.clear()
    
    def get_sma(self, period: int) -> float:
        """실시간 SMA"""
        if len(self.prices) < period:
            return np.nan
        
        cache_key = f'sma_{period}'
        if cache_key not in self.cached_indicators:
            self.cached_indicators[cache_key] = np.mean(self.prices[-period:])
        
        return self.cached_indicators[cache_key]
    
    def get_ema(self, period: int, alpha: Optional[float] = None) -> float:
        """실시간 EMA"""
        if len(self.prices) < period:
            return np.nan
        
        if alpha is None:
            alpha = 2.0 / (period + 1)
        
        cache_key = f'ema_{period}'
        
        if cache_key not in self.cached_indicators:
            # 초기 EMA 계산 (SMA로 시작)
            ema = np.mean(self.prices[:period])
            
            # 나머지 값들에 대해 EMA 계산
            for price in self.prices[period:]:
                ema = alpha * price + (1 - alpha) * ema
            
            self.cached_indicators[cache_key] = ema
        
        return self.cached_indicators[cache_key]
    
    def get_rsi(self, period: int = 14) -> float:
        """실시간 RSI"""
        if len(self.prices) < period + 1:
            return np.nan
        
        cache_key = f'rsi_{period}'
        
        if cache_key not in self.cached_indicators:
            price_changes = np.diff(self.prices[-(period+1):])
            gains = np.where(price_changes > 0, price_changes, 0)
            losses = np.where(price_changes < 0, -price_changes, 0)
            
            avg_gain = np.mean(gains)
            avg_loss = np.mean(losses)
            
            if avg_loss == 0:
                rsi = 100
            else:
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))
            
            self.cached_indicators[cache_key] = rsi
        
        return self.cached_indicators[cache_key]
    
    def get_bollinger_bands(self, period: int = 20, std_dev: float = 2.0) -> Tuple[float, float, float]:
        """실시간 볼린저 밴드"""
        if len(self.prices) < period:
            return np.nan, np.nan, np.nan
        
        cache_key = f'bb_{period}_{std_dev}'
        
        if cache_key not in self.cached_indicators:
            recent_prices = self.prices[-period:]
            middle = np.mean(recent_prices)
            std = np.std(recent_prices)
            
            upper = middle + std_dev * std
            lower = middle - std_dev * std
            
            self.cached_indicators[cache_key] = (upper, middle, lower)
        
        return self.cached_indicators[cache_key]
    
    def get_macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float, float]:
        """실시간 MACD"""
        if len(self.prices) < slow:
            return np.nan, np.nan, np.nan
        
        cache_key = f'macd_{fast}_{slow}_{signal}'
        
        if cache_key not in self.cached_indicators:
            ema_fast = self.get_ema(fast)
            ema_slow = self.get_ema(slow)
            
            if np.isnan(ema_fast) or np.isnan(ema_slow):
                return np.nan, np.nan, np.nan
            
            macd_line = ema_fast - ema_slow
            
            # MACD 시그널 계산을 위해 임시로 MACD 라인들 저장
            if not hasattr(self, 'macd_history'):
                self.macd_history = []
            
            self.macd_history.append(macd_line)
            if len(self.macd_history) > self.max_periods:
                self.macd_history.pop(0)
            
            if len(self.macd_history) >= signal:
                # MACD 라인의 EMA가 시그널 라인
                alpha = 2.0 / (signal + 1)
                signal_line = np.mean(self.macd_history[:signal])  # 초기값
                
                for macd_val in self.macd_history[signal:]:
                    signal_line = alpha * macd_val + (1 - alpha) * signal_line
                
                histogram = macd_line - signal_line
            else:
                signal_line = np.nan
                histogram = np.nan
            
            self.cached_indicators[cache_key] = (macd_line, signal_line, histogram)
        
        return self.cached_indicators[cache_key]
    
    def get_current_state(self) -> Dict:
        """현재 모든 지표 상태 반환"""
        if len(self.prices) == 0:
            return {}
        
        current_price = self.prices[-1]
        
        # 기본 지표들
        state = {
            'price': current_price,
            'sma_5': self.get_sma(5),
            'sma_20': self.get_sma(20),
            'ema_12': self.get_ema(12),
            'ema_26': self.get_ema(26),
            'rsi': self.get_rsi(),
        }
        
        # 볼린저 밴드
        bb_upper, bb_middle, bb_lower = self.get_bollinger_bands()
        state.update({
            'bb_upper': bb_upper,
            'bb_middle': bb_middle,
            'bb_lower': bb_lower,
            'bb_position': (current_price - bb_lower) / (bb_upper - bb_lower) if not np.isnan(bb_upper) else np.nan
        })
        
        # MACD
        macd, macd_signal, macd_hist = self.get_macd()
        state.update({
            'macd': macd,
            'macd_signal': macd_signal,
            'macd_histogram': macd_hist
        })
        
        return state


# 유틸리티 함수들
def normalize_indicators(indicators_df: pd.DataFrame, method: str = 'zscore') -> pd.DataFrame:
    """
    지표들을 정규화
    
    Args:
        indicators_df: 지표 데이터프레임
        method: 'zscore', 'minmax', 'robust'
    """
    normalized_df = indicators_df.copy()
    
    for column in normalized_df.columns:
        if column in ['open', 'high', 'low', 'close', 'volume']:
            continue  # 원시 가격/거래량은 건드리지 않음
        
        if method == 'zscore':
            mean = normalized_df[column].mean()
            std = normalized_df[column].std()
            normalized_df[column] = (normalized_df[column] - mean) / (std + 1e-8)
        
        elif method == 'minmax':
            min_val = normalized_df[column].min()
            max_val = normalized_df[column].max()
            normalized_df[column] = (normalized_df[column] - min_val) / (max_val - min_val + 1e-8)
        
        elif method == 'robust':
            median = normalized_df[column].median()
            mad = np.median(np.abs(normalized_df[column] - median))
            normalized_df[column] = (normalized_df[column] - median) / (mad + 1e-8)
    
    return normalized_df


def get_indicator_importance(indicators_df: pd.DataFrame, target: pd.Series, method: str = 'correlation') -> Dict[str, float]:
    """
    지표들의 중요도 계산
    
    Args:
        indicators_df: 지표 데이터프레임
        target: 타겟 변수 (예: 다음 시점 수익률)
        method: 'correlation', 'mutual_info'
    """
    importance = {}
    
    if method == 'correlation':
        for column in indicators_df.columns:
            if column not in ['open', 'high', 'low', 'close', 'volume']:
                corr = indicators_df[column].corr(target)
                importance[column] = abs(corr) if not np.isnan(corr) else 0
    
    elif method == 'mutual_info':
        from sklearn.feature_selection import mutual_info_regression
        
        # 결측값 처리
        clean_data = indicators_df.dropna()
        clean_target = target.loc[clean_data.index]
        
        feature_cols = [col for col in clean_data.columns if col not in ['open', 'high', 'low', 'close', 'volume']]
        X = clean_data[feature_cols]
        
        mi_scores = mutual_info_regression(X, clean_target)
        importance = dict(zip(feature_cols, mi_scores))
    
    return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))


def create_signal_from_indicators(indicators_df: pd.DataFrame, strategy: str = 'combined') -> pd.Series:
    """
    기술적 지표들로부터 매매 신호 생성
    
    Args:
        indicators_df: 지표 데이터프레임
        strategy: 'rsi_oversold', 'bb_mean_reversion', 'macd_crossover', 'combined'
    
    Returns:
        신호 시리즈 (-1: 매도, 0: 보유, 1: 매수)
    """
    signals = pd.Series(0, index=indicators_df.index)
    
    if strategy == 'rsi_oversold':
        # RSI 과매도/과매수 전략
        signals[(indicators_df['rsi'] < 30)] = 1  # 매수
        signals[(indicators_df['rsi'] > 70)] = -1  # 매도
    
    elif strategy == 'bb_mean_reversion':
        # 볼린저 밴드 평균회귀 전략
        signals[indicators_df['bb_position'] < 0.2] = 1  # 하단 근처에서 매수
        signals[indicators_df['bb_position'] > 0.8] = -1  # 상단 근처에서 매도
    
    elif strategy == 'macd_crossover':
        # MACD 크로스오버 전략
        macd_cross = (indicators_df['macd'] > indicators_df['macd_signal']) & \
                     (indicators_df['macd'].shift(1) <= indicators_df['macd_signal'].shift(1))
        signals[macd_cross] = 1
        
        macd_cross_down = (indicators_df['macd'] < indicators_df['macd_signal']) & \
                          (indicators_df['macd'].shift(1) >= indicators_df['macd_signal'].shift(1))
        signals[macd_cross_down] = -1
    
    elif strategy == 'combined':
        # 복합 전략
        buy_conditions = [
            indicators_df['rsi'] < 40,
            indicators_df['bb_position'] < 0.3,
            indicators_df['macd'] > indicators_df['macd_signal'],
            indicators_df['close'] > indicators_df['sma_20']
        ]
        
        sell_conditions = [
            indicators_df['rsi'] > 60,
            indicators_df['bb_position'] > 0.7,
            indicators_df['macd'] < indicators_df['macd_signal'],
            indicators_df['close'] < indicators_df['sma_20']
        ]
        
        # 3개 이상의 조건이 만족되면 신호 발생
        buy_score = sum(buy_conditions)
        sell_score = sum(sell_conditions)
        
        signals[buy_score >= 3] = 1
        signals[sell_score >= 3] = -1
    
    return signals