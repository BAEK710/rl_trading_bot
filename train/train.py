import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.multiprocessing as mp
from typing import Dict, List, Optional

# 프로젝트 모듈 임포트
from envs.trading_env import TradingEnv, MultiAssetTradingEnv
from agents.ppo_agent import PPOAgent, create_ppo_agent
from utils.make_env import create_training_env
from utils.buffer import RolloutBuffer
from utils.logger import WandbLogger
from utils.data_loader import DataLoader, MultiAssetDataLoader

# GPU 최적화 설정
torch.backends.cudnn.benchmark = True  # 고정된 입력 크기에서 성능 향상
torch.backends.cuda.matmul.allow_tf32 = True  # A100에서 TF32 활용
torch.backends.cudnn.allow_tf32 = True

class ParallelPPOTrainer:
    """
    병렬 PPO 트레이너
    A100 GPU 최적화 및 WandB 연동
    """
    
    def __init__(
        self,
        # 환경 설정
        data_paths: List[str],
        n_envs: int = 16,
        sequence_length: int = 60,
        
        # 에이전트 설정
        hidden_dim: int = 512,
        lstm_hidden: int = 256,
        num_lstm_layers: int = 2,
        
        # PPO 하이퍼파라미터
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 256,
        
        # 학습 설정
        total_timesteps: int = 1_000_000,
        rollout_steps: int = 2048,
        eval_frequency: int = 10000,
        save_frequency: int = 50000,
        
        # 기타 설정
        device: str = 'cuda',
        use_mixed_precision: bool = True,
        compile_model: bool = True,
        num_workers: int = 4,
        
        # 로깅 설정
        project_name: str = "crypto-trading-bot",
        experiment_name: Optional[str] = None,
        log_dir: str = "./logs",
        model_dir: str = "./models",
        wandb_key: Optional[str] = None,
        
        # 고급 설정
        reward_type: str = 'profit_based',
        enable_short: bool = True,
        trading_fee: float = 0.001,
        initial_balance: float = 10000,
        normalize_env: bool = True,
    ):
        
        self.data_paths = data_paths
        self.n_envs = n_envs
        self.sequence_length = sequence_length
        
        # 디바이스 설정
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"디바이스: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"CUDA 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 환경 생성
        print("병렬 환경 생성 중...")
        self.vec_env = create_training_env(
            env_class=TradingEnv,
            data_paths=data_paths,
            n_envs=n_envs,
            normalize=normalize_env,
            sequence_length=sequence_length,
            reward_type=reward_type,
            enable_short=enable_short,
            trading_fee=trading_fee,
            initial_balance=initial_balance,
            data_split='train',
            random_start=True
        )
        
        # 관찰/액션 공간 정보
        self.observation_shape = self.vec_env.observation_space.shape
        self.action_dim = self.vec_env.action_space.shape[0]
        
        print(f"환경 설정:")
        print(f"  병렬 환경 수: {n_envs}")
        print(f"  관찰 공간: {self.observation_shape}")
        print(f"  액션 공간: {self.action_dim}")
        
        # PPO 에이전트 생성
        print("PPO 에이전트 생성 중...")
        self.agent = create_ppo_agent(
            observation_shape=self.observation_shape,
            action_dim=self.action_dim,
            lr=learning_rate,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            n_epochs=n_epochs,
            batch_size=batch_size,
            device=device,
            use_mixed_precision=use_mixed_precision,
            compile_model=compile_model,
            hidden_dim=hidden_dim,
            lstm_hidden=lstm_hidden,
            num_lstm_layers=num_lstm_layers
        )
        
        # 롤아웃 버퍼 생성
        self.rollout_buffer = RolloutBuffer(
            buffer_size=rollout_steps,
            observation_space_shape=self.observation_shape,
            action_space_shape=(self.action_dim,),
            device=self.device,
            gae_lambda=gae_lambda,
            gamma=gamma,
            n_envs=n_envs
        )
        
        # 학습 설정
        self.total_timesteps = total_timesteps
        self.rollout_steps = rollout_steps
        self.eval_frequency = eval_frequency
        self.save_frequency = save_frequency
        
        # 디렉토리 생성
        self.log_dir = Path(log_dir)
        self.model_dir = Path(model_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # WandB 로거 설정
        if experiment_name is None:
            experiment_name = f"ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.logger = WandbLogger(
            project_name=project_name,
            experiment_name=experiment_name,
            config={
                'n_envs': n_envs,
                'sequence_length': sequence_length,
                'hidden_dim': hidden_dim,
                'lstm_hidden': lstm_hidden,
                'learning_rate': learning_rate,
                'gamma': gamma,
                'gae_lambda': gae_lambda,
                'clip_range': clip_range,
                'ent_coef': ent_coef,
                'vf_coef': vf_coef,
                'n_epochs': n_epochs,
                'batch_size': batch_size,
                'total_timesteps': total_timesteps,
                'rollout_steps': rollout_steps,
                'reward_type': reward_type,
                'trading_fee': trading_fee,
                'device': str(self.device)
            },
            log_dir=str(self.log_dir),
            wandb_key=wandb_key
        )
        
        # 학습 상태 추적
        self.global_step = 0
        self.episode_count = 0
        self.best_reward = -float('inf')
        self.start_time = None
        
        print("PPO 트레이너 초기화 완료!")
    
    def collect_rollouts(self) -> Dict[str, float]:
        """롤아웃 데이터 수집"""
        self.agent.set_training_mode(False)
        
        # 통계 추적
        episode_rewards = []
        episode_lengths = []
        trading_stats = []
        
        # 관찰값 초기화
        obs = self.vec_env.reset()
        self.agent.reset_hidden_state()
        
        # 롤아웃 수집
        for step in range(self.rollout_steps):
            # 액션 선택
            with torch.no_grad():
                actions, values = self.agent.predict(obs, deterministic=False)
            
            # 환경 스텝
            new_obs, rewards, dones, infos = self.vec_env.step(actions)
            
            # 버퍼에 저장
            self.rollout_buffer.add(
                obs=obs,
                action=actions,
                reward=rewards,
                episode_start=dones,  # 이전 스텝에서 종료된 환경들
                value=torch.FloatTensor(values).to(self.device),
                log_prob=torch.FloatTensor(np.zeros(len(actions))).to(self.device)  # 임시값, 실제로는 predict에서 반환
            )
            
            # 에피소드 완료 처리
            for i, (done, info) in enumerate(zip(dones, infos)):
                if done:
                    self.episode_count += 1
                    
                    if 'total_value' in info:
                        episode_rewards.append(info['total_value'] - 10000)  # 초기 잔고 차감
                        
                    if 'step' in info:
                        episode_lengths.append(info['step'])
                    
                    # 트레이딩 통계
                    if hasattr(self.vec_env.envs[i], 'get_portfolio_stats'):
                        try:
                            stats = self.vec_env.envs[i].get_portfolio_stats()
                            if stats:
                                trading_stats.append(stats)
                        except:
                            pass
            
            # 다음 관찰값으로 업데이트
            obs = new_obs
            self.global_step += self.n_envs
        
        # 롤아웃 통계 계산
        rollout_stats = {
            'mean_episode_reward': np.mean(episode_rewards) if episode_rewards else 0.0,
            'std_episode_reward': np.std(episode_rewards) if episode_rewards else 0.0,
            'mean_episode_length': np.mean(episode_lengths) if episode_lengths else 0.0,
            'num_episodes': len(episode_rewards),
            'global_step': self.global_step
        }
        
        # 트레이딩 통계 평균
        if trading_stats:
            for key in ['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']:
                values = [stats.get(key, 0) for stats in trading_stats if key in stats]
                if values:
                    rollout_stats[f'mean_{key}'] = np.mean(values)
        
        return rollout_stats
    
    def train_step(self) -> Dict[str, float]:
        """단일 학습 스텝"""
        # 롤아웃 수집
        rollout_stats = self.collect_rollouts()
        
        # PPO 학습
        self.agent.set_training_mode(True)
        learn_stats = self.agent.learn(self.rollout_buffer)
        
        # 버퍼 리셋
        self.rollout_buffer.reset()
        
        # 통계 합치기
        combined_stats = {**rollout_stats, **learn_stats}
        
        return combined_stats
    
    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """모델 평가"""
        print(f"평가 중... ({num_episodes} 에피소드)")
        
        # 평가용 환경 생성 (validation 데이터)
        eval_env = create_training_env(
            env_class=TradingEnv,
            data_paths=self.data_paths,
            n_envs=min(4, self.n_envs),  # 적은 수의 환경으로 평가
            normalize=True,
            sequence_length=self.sequence_length,
            data_split='validation',
            random_start=False  # 평가시엔 일정한 시작점
        )
        
        self.agent.set_training_mode(False)
        
        episode_rewards = []
        episode_stats = []
        
        for episode in range(num_episodes):
            obs = eval_env.reset()
            self.agent.reset_hidden_state()
            
            episode_reward = 0
            done = False
            
            while not done:
                actions, _ = self.agent.predict(obs, deterministic=True)
                obs, rewards, dones, infos = eval_env.step(actions)
                
                episode_reward += np.mean(rewards)
                done = np.any(dones)
                
                # 포트폴리오 통계 수집
                for info in infos:
                    if 'total_value' in info:
                        episode_reward = info['total_value'] - 10000
            
            episode_rewards.append(episode_reward)
            
            # 첫 번째 환경의 통계만 사용
            try:
                stats = eval_env.envs[0].get_portfolio_stats()
                if stats:
                    episode_stats.append(stats)
            except:
                pass
        
        eval_env.close()
        
        # 평가 결과
        eval_results = {
            'eval_mean_reward': np.mean(episode_rewards),
            'eval_std_reward': np.std(episode_rewards),
            'eval_min_reward': np.min(episode_rewards),
            'eval_max_reward': np.max(episode_rewards)
        }
        
        # 트레이딩 통계 평균
        if episode_stats:
            for key in ['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate', 'annualized_return']:
                values = [stats.get(key, 0) for stats in episode_stats if key in stats]
                if values:
                    eval_results[f'eval_{key}'] = np.mean(values)
        
        print(f"평가 완료: 평균 보상 = {eval_results['eval_mean_reward']:.2f}")
        
        return eval_results
    
    def save_model(self, suffix: str = ""):
        """모델 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"ppo_model_{timestamp}{suffix}.pt"
        model_path = self.model_dir / model_name
        
        self.agent.save(str(model_path))
        
        # 최고 성능 모델 별도 저장
        if suffix == "_best":
            best_path = self.model_dir / "best_model.pt"
            self.agent.save(str(best_path))
        
        return str(model_path)
    
    def load_model(self, model_path: str):
        """모델 로드"""
        self.agent.load(model_path)
        print(f"모델 로드 완료: {model_path}")
    
    def train(self, resume_from: Optional[str] = None):
        """메인 학습 루프"""
        
        if resume_from:
            self.load_model(resume_from)
            print(f"학습 재개: {resume_from}")
        
        print("=" * 50)
        print("PPO 학습 시작!")
        print(f"총 타임스텝: {self.total_timesteps:,}")
        print(f"롤아웃 스텝: {self.rollout_steps:,}")
        print(f"예상 반복 횟수: {self.total_timesteps // (self.rollout_steps * self.n_envs):,}")
        print("=" * 50)
        
        self.start_time = time.time()
        last_eval_step = 0
        last_save_step = 0
        
        try:
            while self.global_step < self.total_timesteps:
                iteration = self.global_step // (self.rollout_steps * self.n_envs)
                
                # 학습 스텝
                step_start = time.time()
                train_stats = self.train_step()
                step_time = time.time() - step_start
                
                # 진행 상황 출력
                if iteration % 10 == 0:
                    self._print_progress(iteration, train_stats, step_time)
                
                # 로깅
                log_stats = {
                    **train_stats,
                    'iteration': iteration,
                    'fps': (self.rollout_steps * self.n_envs) / step_time,
                    'time_elapsed': time.time() - self.start_time
                }
                
                # GPU 메모리 사용량
                memory_stats = self.agent.get_memory_usage()
                log_stats.update({f'gpu_{k}': v for k, v in memory_stats.items()})
                
                self.logger.log(log_stats, step=self.global_step)
                
                # 평가
                if self.global_step - last_eval_step >= self.eval_frequency:
                    eval_stats = self.evaluate()
                    self.logger.log(eval_stats, step=self.global_step)
                    
                    # 최고 성능 모델 저장
                    current_reward = eval_stats['eval_mean_reward']
                    if current_reward > self.best_reward:
                        self.best_reward = current_reward
                        self.save_model("_best")
                        print(f"새로운 최고 성능! 보상: {current_reward:.2f}")
                    
                    last_eval_step = self.global_step
                
                # 정기 저장
                if self.global_step - last_save_step >= self.save_frequency:
                    self.save_model()
                    last_save_step = self.global_step
                
                # 메모리 정리
                if iteration % 100 == 0:
                    torch.cuda.empty_cache()
        
        except KeyboardInterrupt:
            print("\n학습 중단됨. 모델 저장 중...")
            self.save_model("_interrupted")
        
        except Exception as e:
            print(f"\n학습 중 오류 발생: {e}")
            self.save_model("_error")
            raise
        
        finally:
            # 최종 모델 저장
            final_model_path = self.save_model("_final")
            print(f"\n학습 완료!")
            print(f"최종 모델 저장: {final_model_path}")
            print(f"총 학습 시간: {time.time() - self.start_time:.1f}초")
            print(f"총 에피소드: {self.episode_count}")
            
            # 환경 정리
            self.vec_env.close()
            self.logger.finish()
    
    def _print_progress(self, iteration: int, stats: Dict[str, float], step_time: float):
        """학습 진행 상황 출력"""
        elapsed = time.time() - self.start_time
        fps = (self.rollout_steps * self.n_envs) / step_time
        
        print(f"\n[Iteration {iteration:4d}] "
              f"Step: {self.global_step:8,} / {self.total_timesteps:,} "
              f"({100 * self.global_step / self.total_timesteps:.1f}%)")
        
        print(f"  Time: {elapsed/60:.1f}min | FPS: {fps:.0f} | "
              f"Episodes: {self.episode_count}")
        
        if 'mean_episode_reward' in stats:
            print(f"  Reward: {stats['mean_episode_reward']:8.2f} ± {stats.get('std_episode_reward', 0):6.2f}")
        
        if 'policy_loss' in stats:
            print(f"  Losses - Policy: {stats['policy_loss']:.4f}, "
                  f"Value: {stats['value_loss']:.4f}, "
                  f"Entropy: {stats['entropy_loss']:.4f}")
        
        if 'kl_divergence' in stats:
            print(f"  KL: {stats['kl_divergence']:.6f} | "
                  f"Clip: {stats.get('clip_fraction', 0):.3f} | "
                  f"LR: {stats.get('learning_rate', 0):.2e}")
        
        # 트레이딩 통계
        trading_metrics = ['mean_total_return', 'mean_sharpe_ratio', 'mean_max_drawdown', 'mean_win_rate']
        trading_values = [stats.get(m, 0) for m in trading_metrics if m in stats]
        if any(v != 0 for v in trading_values):
            print(f"  Trading - Return: {stats.get('mean_total_return', 0):6.3f}, "
                  f"Sharpe: {stats.get('mean_sharpe_ratio', 0):6.3f}, "
                  f"DD: {stats.get('mean_max_drawdown', 0):6.3f}, "
                  f"WinRate: {stats.get('mean_win_rate', 0):6.3f}")


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description="Crypto Trading Bot PPO Training")
    
    # 데이터 설정
    parser.add_argument('--data-dir', type=str, default='data', help='데이터 디렉토리')
    parser.add_argument('--assets', type=str, nargs='+', default=['BTC'], help='거래할 자산들')
    
    # 환경 설정
    parser.add_argument('--n-envs', type=int, default=16, help='병렬 환경 수')
    parser.add_argument('--sequence-length', type=int, default=60, help='시퀀스 길이')
    
    # 네트워크 설정
    parser.add_argument('--hidden-dim', type=int, default=512, help='히든 차원')
    parser.add_argument('--lstm-hidden', type=int, default=256, help='LSTM 히든 차원')
    parser.add_argument('--num-lstm-layers', type=int, default=2, help='LSTM 레이어 수')
    
    # PPO 설정
    parser.add_argument('--lr', type=float, default=3e-4, help='학습률')
    parser.add_argument('--gamma', type=float, default=0.99, help='할인율')
    parser.add_argument('--gae-lambda', type=float, default=0.95, help='GAE 람다')
    parser.add_argument('--clip-range', type=float, default=0.2, help='PPO 클립 범위')
    parser.add_argument('--ent-coef', type=float, default=0.01, help='엔트로피 계수')
    parser.add_argument('--vf-coef', type=float, default=0.5, help='가치 함수 계수')
    parser.add_argument('--n-epochs', type=int, default=10, help='PPO 에포크 수')
    parser.add_argument('--batch-size', type=int, default=256, help='배치 크기')
    
    # 학습 설정
    parser.add_argument('--total-timesteps', type=int, default=1_000_000, help='총 타임스텝')
    parser.add_argument('--rollout-steps', type=int, default=2048, help='롤아웃 스텝')
    parser.add_argument('--eval-freq', type=int, default=10000, help='평가 주기')
    parser.add_argument('--save-freq', type=int, default=50000, help='저장 주기')
    
    # 기타 설정
    parser.add_argument('--device', type=str, default='cuda', help='디바이스')
    parser.add_argument('--no-mixed-precision', action='store_true', help='Mixed precision 비활성화')
    parser.add_argument('--no-compile', action='store_true', help='모델 컴파일 비활성화')
    
    # 로깅 설정
    parser.add_argument('--project-name', type=str, default='crypto-trading-bot', help='WandB 프로젝트명')
    parser.add_argument('--experiment-name', type=str, default=None, help='실험명')
    parser.add_argument('--wandb-key', type=str, default=None, help='WandB API 키')
    
    # 모델 설정
    parser.add_argument('--resume-from', type=str, default=None, help='재개할 모델 경로')
    
    # 트레이딩 설정
    parser.add_argument('--reward-type', type=str, default='profit_based', 
                       choices=['profit_based', 'sharpe_based', 'sortino_based'], help='보상 타입')
    parser.add_argument('--trading-fee', type=float, default=0.001, help='거래 수수료')
    parser.add_argument('--initial-balance', type=float, default=10000, help='초기 잔고')
    
    args = parser.parse_args()
    
    # 데이터 경로 설정
    data_paths = []
    for asset in args.assets:
        data_path = os.path.join(args.data_dir, f"{asset}_15min.csv")
        if not os.path.exists(data_path):
            print(f"경고: 데이터 파일을 찾을 수 없습니다: {data_path}")
        else:
            data_paths.append(data_path)
    
    if not data_paths:
        print("에러: 사용 가능한 데이터 파일이 없습니다!")
        return
    
    print(f"사용할 데이터: {data_paths}")
    
    # GPU 설정 확인
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA를 사용할 수 없습니다. CPU로 전환합니다.")
        args.device = 'cpu'
    
    # 트레이너 생성
    trainer = ParallelPPOTrainer(
        # 환경 설정
        data_paths=data_paths,
        n_envs=args.n_envs,
        sequence_length=args.sequence_length,
        
        # 네트워크 설정
        hidden_dim=args.hidden_dim,
        lstm_hidden=args.lstm_hidden,
        num_lstm_layers=args.num_lstm_layers,
        
        # PPO 설정
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        
        # 학습 설정
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        eval_frequency=args.eval_freq,
        save_frequency=args.save_freq,
        
        # 기타 설정
        device=args.device,
        use_mixed_precision=not args.no_mixed_precision,
        compile_model=not args.no_compile,
        
        # 로깅 설정
        project_name=args.project_name,
        experiment_name=args.experiment_name,
        wandb_key=args.wandb_key,
        
        # 트레이딩 설정
        reward_type=args.reward_type,
        trading_fee=args.trading_fee,
        initial_balance=args.initial_balance
    )
    
    # 학습 시작
    trainer.train(resume_from=args.resume_from)


if __name__ == "__main__":
    # 멀티프로세싱 설정
    mp.set_start_method('spawn', force=True)
    
    main()