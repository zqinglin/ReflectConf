# unified_reasoning_system_perfect.py

import os
import json
import time
import threading
from pathlib import Path
import numpy as np
from openai import OpenAI
from tqdm import tqdm
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dynasor.core.evaluator import math_equal, parse_latex, parse_expr, latex2sympy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# --- 1. 配置模块 ---
class Config:
    """统一管理所有配置参数"""
    # 模型路径配置
    DEEPCONF_MODEL_PATH: str = os.getenv("DEEPCONF_MODEL_PATH", "Qwen/Qwen3-8B")  # DeepConf模型
    REFLECTION_MODEL_PATH: str = os.getenv("REFLECTION_MODEL_PATH", "Qwen/Qwen3-8B")  # 反思模型
    
    # vLLM服务器配置 - 双端口支持
    DEEPCONF_API_BASE_URL: str = os.getenv("DEEPCONF_API_BASE_URL", "http://localhost:8000/v1")  # DeepConf端口
    REFLECTION_API_BASE_URL: str = os.getenv("REFLECTION_API_BASE_URL", "http://localhost:8002/v1")  # 反思端口
    API_KEY: str = os.getenv("API_KEY", "vllm")
    
    # 数据集配置
    DATASET_FILE: str = os.getenv("DATASET_FILE", str(DATA_DIR / "aime25.jsonl"))

    # 在线推理算法参数
    WARMUP_TRACES: int = 8 
    CALIBRATION_PROBLEMS: int = 10  # 新增：用于全局校准的问题数量
    TOTAL_BUDGET: int = 32
    CONFIDENCE_PERCENTILE: int = 90  # DeepConf使用90%, 可以调整为10%等
    CONFIDENCE_WINDOW_SIZE: int = 2048
    
    # 置信度阈值的绝对下限
    ABSOLUTE_MIN_CONF_BAR: float = 0.0
    
    # 生成参数
    TEMPERATURE: float = 0.6
    MAX_TOKENS: int = 40000
    TOP_P: float = 0.95
    TOP_LOGPROBS: int = 20

    # 测试模式配置
    SINGLE_TEST_MODE: bool = os.getenv("SINGLE_TEST_MODE", "false").lower() == "true"  # True为单问题测试，False为benchmark
    QUESTION_ID: int = int(os.getenv("QUESTION_ID", "0"))  # 单问题测试时使用的问题ID
    RUN_ID: int = int(os.getenv("RUN_ID", "0"))  # 运行ID
    
    # 输出配置
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", str(OUTPUT_ROOT / "outputs_pro_aime"))
    SUMMARY_FILE: str = "benchmark_summary.json"  # 实时宏观统计
    DETAILED_FILE: str = "benchmark_detailed.json"  # 详细过程数据
    
    # 并行处理配置
    MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "8"))  # 并行处理的最大工作线程数
    ENABLE_PARALLEL: bool = os.getenv("ENABLE_PARALLEL", "true").lower() == "true"  # 是否启用并行处理

    def __init__(self):
        for key, value in self.__class__.__dict__.items():
            if key.isupper() and not key.startswith("__") and not callable(value):
                setattr(self, key, value)

# --- 2. 实时结果记录器 ---
class ResultRecorder:
    """实时记录和更新结果的类"""
    
    def __init__(self, config: Config):
        self.config = config
        self.summary_file = os.path.join(config.OUTPUT_DIR, config.SUMMARY_FILE)
        self.detailed_file = os.path.join(config.OUTPUT_DIR, config.DETAILED_FILE)
        
        # 创建输出目录
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        
        # 初始化文件
        self._init_summary_file()
        self._init_detailed_file()
        
        # 线程锁，确保并发写入安全
        self.lock = threading.Lock()
    
    def _init_summary_file(self):
        """初始化宏观统计文件"""
        initial_summary = {
            "experiment_info": {
                "start_time": datetime.now().isoformat(),
                "dataset_file": self.config.DATASET_FILE,
                "deepconf_model": self.config.DEEPCONF_MODEL_PATH,
                "reflection_model": self.config.REFLECTION_MODEL_PATH,
                "total_budget": self.config.TOTAL_BUDGET,
                "warmup_traces": self.config.WARMUP_TRACES,
            },
            "deepconf_results": {
                "problems_completed": 0,
                "problems_correct": 0,
                "accuracy": 0.0,
                "total_tokens": 0,
                "total_time": 0.0,
                "avg_time_per_problem": 0.0,
                "avg_tokens_per_problem": 0.0,
            },
            "reflection_results": {
                "problems_completed": 0,
                "problems_correct": 0,
                "accuracy": 0.0,
                "total_tokens": 0,
                "total_time": 0.0,
                "avg_time_per_problem": 0.0,
                "avg_tokens_per_problem": 0.0,
            },
            "comparison": {
                "accuracy_difference": 0.0,  # reflection - deepconf
                "token_efficiency": 0.0,     # deepconf_tokens / reflection_tokens
                "time_efficiency": 0.0,      # deepconf_time / reflection_time
            },
            "last_updated": datetime.now().isoformat(),
        }
        
        with open(self.summary_file, 'w', encoding='utf-8') as f:
            json.dump(initial_summary, f, indent=2, ensure_ascii=False)
    
    def _init_detailed_file(self):
        """初始化详细数据文件"""
        initial_detailed = {
            "experiment_info": {
                "start_time": datetime.now().isoformat(),
                "config": self.config.__dict__.copy(),
            },
            "problems": []
        }
        
        with open(self.detailed_file, 'w', encoding='utf-8') as f:
            json.dump(initial_detailed, f, indent=2, ensure_ascii=False)
    
    def update_summary(self, mode: str, problem_result: Dict):
        """更新宏观统计文件"""
        with self.lock:
            # 读取当前数据
            with open(self.summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            
            # 更新对应模式的统计
            mode_key = f"{mode}_results"
            if mode_key in summary:
                results = summary[mode_key]
                results["problems_completed"] += 1
                if problem_result.get("is_correct", False):
                    results["problems_correct"] += 1
                
                results["accuracy"] = results["problems_correct"] / results["problems_completed"]
                results["total_tokens"] += problem_result.get("total_tokens", 0)
                results["total_time"] += problem_result.get("execution_time", 0)
                results["avg_time_per_problem"] = results["total_time"] / results["problems_completed"]
                results["avg_tokens_per_problem"] = results["total_tokens"] / results["problems_completed"]
            
            # 更新对比数据
            if (summary["deepconf_results"]["problems_completed"] > 0 and 
                summary["reflection_results"]["problems_completed"] > 0):
                
                summary["comparison"]["accuracy_difference"] = (
                    summary["reflection_results"]["accuracy"] - 
                    summary["deepconf_results"]["accuracy"]
                )
                
                if summary["reflection_results"]["total_tokens"] > 0:
                    summary["comparison"]["token_efficiency"] = (
                        summary["deepconf_results"]["total_tokens"] / 
                        summary["reflection_results"]["total_tokens"]
                    )
                
                if summary["reflection_results"]["total_time"] > 0:
                    summary["comparison"]["time_efficiency"] = (
                        summary["deepconf_results"]["total_time"] / 
                        summary["reflection_results"]["total_time"]
                    )
            
            # 更新时间戳
            summary["last_updated"] = datetime.now().isoformat()
            
            # 写回文件
            with open(self.summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
    
    def add_detailed_result(self, problem_id: int, problem_data: Dict):
        """添加详细结果到详细数据文件"""
        with self.lock:
            # 读取当前数据
            with open(self.detailed_file, 'r', encoding='utf-8') as f:
                detailed = json.load(f)
            
            # 添加新问题的数据
            problem_entry = {
                "problem_id": problem_id,
                "timestamp": datetime.now().isoformat(),
                **problem_data
            }
            
            detailed["problems"].append(problem_entry)
            
            # 写回文件
            with open(self.detailed_file, 'w', encoding='utf-8') as f:
                json.dump(detailed, f, indent=2, ensure_ascii=False)
    
    def print_realtime_stats(self):
        """打印实时统计信息"""
        try:
            with open(self.summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            
            print(f"\n{'='*60}")
            print("📊 REAL-TIME STATISTICS")
            print(f"{'='*60}")
            
            deepconf = summary["deepconf_results"]
            reflection = summary["reflection_results"]
            comparison = summary["comparison"]
            
            print(f"DeepConf:    {deepconf['problems_correct']}/{deepconf['problems_completed']} "
                  f"({deepconf['accuracy']:.2%}) | "
                  f"Tokens: {deepconf['total_tokens']:,} | "
                  f"Time: {deepconf['total_time']:.1f}s")
            
            print(f"Reflection:  {reflection['problems_correct']}/{reflection['problems_completed']} "
                  f"({reflection['accuracy']:.2%}) | "
                  f"Tokens: {reflection['total_tokens']:,} | "
                  f"Time: {reflection['total_time']:.1f}s")
            
            if reflection['problems_completed'] > 0 and deepconf['problems_completed'] > 0:
                print(f"Comparison:  Acc Diff: {comparison['accuracy_difference']:+.2%} | "
                      f"Token Eff: {comparison['token_efficiency']:.2f}x | "
                      f"Time Eff: {comparison['time_efficiency']:.2f}x")
            
            print(f"{'='*60}")
            
        except Exception as e:
            print(f"Error printing stats: {e}")

# --- 3. 辅助函数模块 ---

def prepare_messages(prompt: str, model_path: str) -> List[Dict[str, str]]:
    """根据模型路径准备不同的指令"""
    if "Qwen3-8B" in model_path and "DeepSeek-R1" not in model_path:
        return [
            {"role": "user", "content": prompt + "\nPlease reason step by step, and put your final answer within \\boxed{}."}
        ]
    elif "DeepSeek-R1" in model_path:
        return [
            {"role": "system", "content": "该助手为DeepSeek-R1，由深度求索公司创造。\n今天是2025年5月28日，星期一。\n"},
            {"role": "user", "content": prompt}
        ]
    else:
        return [{"role": "user", "content": prompt}]

def extract_answer(text: str) -> Optional[str]:
    """从文本中提取被\\boxed{}包围的最终答案"""
    if "boxed" in text:
        ans = text.split("boxed")[-1]
        if not ans: 
            return ""
        if ans[0] == "{":
            stack = 1
            a = ""
            for c in ans[1:]:
                if c == "{": 
                    stack += 1
                    a += c
                elif c == "}": 
                    stack -= 1
                    if stack == 0: 
                        break
                    a += c
                else:
                    a += c
            return a.strip()
        else:
            return ans.split("$")[0].strip()
    return None

def parse_func(s):
    """解析答案字符串，与deepconf保持一致"""
    if s is None:
        return s
    for f in [parse_latex, parse_expr, latex2sympy]:
        try:
            return f(s.replace("\\\\", "\\"))
        except:
            try:
                return f(s)
            except:
                pass
    return s

def compute_confidence(logprobs):
    """计算置信度分数，与deepconf保持一致"""
    confs = []
    for lp in logprobs:
        confs.append(round(-sum([l.logprob for l in lp]) / len(lp), 3))
    return confs

def compute_least_grouped(confs, group_size=2048):
    """计算滑动窗口平均置信度，与deepconf保持一致"""
    if len(confs) < group_size:
        return [sum(confs) / len(confs)] if confs else [0]

    sliding_means = []
    for i in range(len(confs) - group_size + 1):
        window = confs[i:i + group_size]
        sliding_means.append(round(sum(window) / len(window), 3))

    return sliding_means

def weighted_majority_vote(answers, weights):
    """执行加权多数投票，与deepconf保持一致"""
    if not answers:
        return None

    answer_weights = {}
    for answer, weight in zip(answers, weights):
        if answer is not None:
            answer_str = str(answer)
            answer_weights[answer_str] = answer_weights.get(answer_str, 0.0) + float(weight)

    if not answer_weights:
        return None

    voted_answer = max(answer_weights.keys(), key=lambda x: answer_weights[x])
    return voted_answer

def create_reflection_prompt(original_prompt: str, partial_path: str) -> str:
    """构建反思Prompt"""
    return f"""
Original Question: {original_prompt}
My reasoning process was interrupted because my confidence dropped significantly, indicating a likely flaw in my most recent steps.
My reasoning so far:
---
{partial_path}
---
Task: Analyze the final part of my reasoning. Identify the error or uncertainty, and provide a corrected, rigorous continuation.
\nPlease reason step by step, and put your final answer within \\boxed{{}}.
"""

# --- 4. 轨迹处理模块 ---
class TraceProcessor:
    """统一处理推理轨迹，与deepconf指标对齐"""
    
    @staticmethod
    def process_trace(choice, trace_id: int, ground_truth: str, window_size: int = 2048) -> Dict:
        """处理单个轨迹并计算各种指标"""
        # 提取基本信息
        text = choice.message.content
        tokens = [t.token for t in choice.logprobs.content] if choice.logprobs.content else []
        
        # 计算置信度
        confs = compute_confidence([t.top_logprobs for t in choice.logprobs.content]) if choice.logprobs.content else []
        sliding_window = compute_least_grouped(confs, group_size=window_size)
        
        # 提取并解析答案
        extracted_answer = extract_answer(text)
        parsed_answer = parse_func(extracted_answer) if extracted_answer else None
        
        # 计算正确性
        is_correct = False
        if extracted_answer is not None and ground_truth is not None:
            try:
                is_correct = math_equal(extracted_answer, ground_truth)
            except:
                is_correct = str(extracted_answer) == str(ground_truth)
        
        trace_data = {
            "trace_id": trace_id,
            "stop_reason": getattr(choice, 'stop_reason', None),
            "finish_reason": getattr(choice, 'finish_reason', None),
            "text": text,
            "tokens": tokens,
            "token_count": len(tokens),
            "confs": confs,
            "group_confs": sliding_window,
            "min_conf": min(sliding_window) if sliding_window else 0,
            "extracted_answer": extracted_answer,
            "parsed_answer": parsed_answer,
            "is_correct": is_correct,
        }
        
        return trace_data

    @staticmethod
    def calculate_statistics(traces: List[Dict], phase_name: str = "") -> Dict:
        """计算统计信息，与deepconf保持一致"""
        if not traces:
            return {}

        total_traces = len(traces)
        correct_traces = sum(1 for t in traces if t['is_correct'])
        total_tokens = sum(t['token_count'] for t in traces)

        # 置信度统计
        min_confs = [t['min_conf'] for t in traces]

        stats = {
            f"{phase_name}_traces": total_traces,
            f"{phase_name}_correct": correct_traces,
            f"{phase_name}_accuracy": correct_traces / total_traces if total_traces > 0 else 0,
            f"{phase_name}_total_tokens": total_tokens,
            f"{phase_name}_avg_tokens_per_trace": total_tokens / total_traces if total_traces > 0 else 0,
            f"{phase_name}_min_conf_mean": np.mean(min_confs) if min_confs else 0,
            f"{phase_name}_min_conf_std": np.std(min_confs) if min_confs else 0,
        }

        return stats

# --- 5. 推理器基类和实现 ---
class BaseReasoner:
    """推理器基类"""
    
    def __init__(self, config: Config, api_base_url: str, model_path: str, reasoner_name: str):
        self.config = config
        self.model_path = model_path
        self.reasoner_name = reasoner_name
        self.client = OpenAI(base_url=api_base_url, api_key=config.API_KEY, timeout=None)
        print(f"{reasoner_name} initialized - Model: {model_path}, URL: {api_base_url}")

    def _run_generation(self, messages: List[Dict], n: int, extra_body: Dict = None) -> List[Any]:
        """封装的vLLM调用函数"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_path,
                messages=messages,
                temperature=self.config.TEMPERATURE,
                top_p=self.config.TOP_P,
                max_tokens=self.config.MAX_TOKENS,
                n=n,
                logprobs=True,
                top_logprobs=self.config.TOP_LOGPROBS,
                extra_body=extra_body or {}
            )
            return response.choices
        except Exception as e:
            print(f"Error during {self.reasoner_name} API call: {e}")
            return []

    def process_single_problem(self, prompt: str, ground_truth: str) -> Dict[str, Any]:
        """处理单个问题的完整流程 - 子类实现"""
        raise NotImplementedError("Subclass must implement process_single_problem")

class DeepConfReasoner(BaseReasoner):
    """DeepConf推理器 - 与原始代码完全对齐"""
    
    def __init__(self, config: Config):
        super().__init__(config, config.DEEPCONF_API_BASE_URL, config.DEEPCONF_MODEL_PATH, "DeepConf")

    def warmup_phase(self, messages: List[Dict], ground_truth: str) -> Tuple[float, List[Dict], Dict]:
        """执行热身阶段"""
        print(f"\n[DeepConf] Warmup Phase ({self.config.WARMUP_TRACES} traces)")
        
        t0 = time.time()
        responses = self._run_generation(messages, n=self.config.WARMUP_TRACES)
        t1 = time.time()
        
        if not responses:
            raise RuntimeError("DeepConf warmup phase failed")
        
        warmup_traces = []
        min_confs = []
        
        for j in range(len(responses)):
            trace_data = TraceProcessor.process_trace(
                responses[j], j, ground_truth, self.config.CONFIDENCE_WINDOW_SIZE
            )
            warmup_traces.append(trace_data)
            min_confs.append(trace_data["min_conf"])
        
        conf_bar = float(np.percentile(min_confs, self.config.CONFIDENCE_PERCENTILE))
        conf_bar = max(conf_bar, self.config.ABSOLUTE_MIN_CONF_BAR)
        
        warmup_stats = TraceProcessor.calculate_statistics(warmup_traces, "warmup")
        warmup_stats["warmup_time"] = t1 - t0
        
        print(f"[DeepConf] Conf bar: {conf_bar:.4f}, Accuracy: {warmup_stats['warmup_accuracy']:.2%}")
        return conf_bar, warmup_traces, warmup_stats

    def reasoning_phase(self, messages: List[Dict], ground_truth: str, conf_bar: float) -> Tuple[List[Dict], Dict]:
        """执行推理阶段 - 标准DeepConf早停"""
        print(f"[DeepConf] Reasoning Phase with early stopping")
        
        real_gen = self.config.TOTAL_BUDGET - self.config.WARMUP_TRACES
        if real_gen <= 0:
            return [], {}
        
        extra_body = {
            "top_k": 0,
            "vllm_xargs": {
                'enable_conf': True,
                'window_size': self.config.CONFIDENCE_WINDOW_SIZE,
                'threshold': conf_bar
            }
        }
        
        t3 = time.time()
        responses = self._run_generation(messages, n=real_gen, extra_body=extra_body)
        t4 = time.time()
        
        reasoning_traces = []
        for j in range(len(responses)):
            trace_data = TraceProcessor.process_trace(
                responses[j], self.config.WARMUP_TRACES + j, ground_truth, self.config.CONFIDENCE_WINDOW_SIZE
            )
            reasoning_traces.append(trace_data)
        
        reasoning_stats = TraceProcessor.calculate_statistics(reasoning_traces, "reasoning")
        reasoning_stats["reasoning_time"] = t4 - t3
        
        print(f"[DeepConf] Generated {len(reasoning_traces)}/{real_gen} traces")
        return reasoning_traces, reasoning_stats

    def voting_phase(self, warmup_traces: List[Dict], reasoning_traces: List[Dict], 
                    conf_bar: float, ground_truth: str) -> Tuple[Any, Dict]:
        """执行投票阶段"""
        answers = []
        weights = []
        total_tokens = 0
        
        # 处理热身轨迹
        for trace in warmup_traces:
            total_tokens += trace['token_count']
            if trace['min_conf'] >= conf_bar:
                answer = trace['extracted_answer']
                if answer is not None:
                    answers.append(answer)
                    weights.append(1)
        
        # 处理推理轨迹
        for trace in reasoning_traces:
            total_tokens += trace['token_count']
            if (trace.get('stop_reason') is not None and 
                'gconf' in str(trace.get('stop_reason'))):
                continue
            
            answer = trace['extracted_answer']
            if answer is not None:
                answers.append(answer)
                weights.append(1)
        
        voted_answer = weighted_majority_vote(answers, weights)
        
        is_voted_correct = False
        if voted_answer is not None and ground_truth:
            try:
                is_voted_correct = math_equal(voted_answer, ground_truth)
            except:
                is_voted_correct = str(voted_answer) == str(ground_truth)
        
        voting_results = {
            "voting_answers": answers,
            "voting_weights": weights,
            "voted_answer": voted_answer,
            "is_voted_correct": is_voted_correct,
            "voting_traces_count": len(answers),
            "voting_total_tokens": total_tokens,
        }
        
        return voted_answer, voting_results

    def process_single_problem(self, prompt: str, ground_truth: str) -> Dict[str, Any]:
        """DeepConf完整流程"""
        start_time = time.time()
        
        messages = prepare_messages(prompt, self.model_path)
        
        # 三阶段处理
        conf_bar, warmup_traces, warmup_stats = self.warmup_phase(messages, ground_truth)
        reasoning_traces, reasoning_stats = self.reasoning_phase(messages, ground_truth, conf_bar)
        voted_answer, voting_results = self.voting_phase(warmup_traces, reasoning_traces, conf_bar, ground_truth)
        
        end_time = time.time()
        
        # 计算总体统计
        all_traces = warmup_traces + reasoning_traces
        overall_stats = TraceProcessor.calculate_statistics(all_traces, "overall")
        
        combined_stats = {**warmup_stats, **reasoning_stats, **overall_stats}
        combined_stats["total_time"] = end_time - start_time
        combined_stats["conf_bar"] = conf_bar
        
        results = {
            "reasoner": "deepconf",
            "question": prompt,
            "ground_truth": ground_truth,
            "conf_bar": conf_bar,
            "warmup_traces": warmup_traces,
            "final_traces": reasoning_traces,
            "voting": voting_results,
            "statistics": combined_stats,
            "execution_time": end_time - start_time,
            "total_tokens": combined_stats.get("overall_total_tokens", 0),
            "is_correct": voting_results["is_voted_correct"],
            "timestamp": datetime.now().isoformat(),
        }
        
        print(f"[DeepConf] Result: {voted_answer} ({'✅' if voting_results['is_voted_correct'] else '❌'})")
        return results

class ReflectionReasoner(BaseReasoner):
    """反思推理器"""
    
    def __init__(self, config: Config):
        super().__init__(config, config.REFLECTION_API_BASE_URL, config.REFLECTION_MODEL_PATH, "Reflection")

    def warmup_phase(self, messages: List[Dict], ground_truth: str) -> Tuple[float, List[Dict], Dict]:
        """执行热身阶段 - 与DeepConf相同"""
        print(f"\n[Reflection] Warmup Phase ({self.config.WARMUP_TRACES} traces)")
        
        t0 = time.time()
        responses = self._run_generation(messages, n=self.config.WARMUP_TRACES)
        t1 = time.time()
        
        if not responses:
            raise RuntimeError("Reflection warmup phase failed")
        
        warmup_traces = []
        min_confs = []
        
        for j in range(len(responses)):
            trace_data = TraceProcessor.process_trace(
                responses[j], j, ground_truth, self.config.CONFIDENCE_WINDOW_SIZE
            )
            warmup_traces.append(trace_data)
            min_confs.append(trace_data["min_conf"])
        
        conf_bar = float(np.percentile(min_confs, self.config.CONFIDENCE_PERCENTILE))
        conf_bar = max(conf_bar, self.config.ABSOLUTE_MIN_CONF_BAR)
        
        warmup_stats = TraceProcessor.calculate_statistics(warmup_traces, "warmup")
        warmup_stats["warmup_time"] = t1 - t0
        
        print(f"[Reflection] Conf bar: {conf_bar:.4f}, Accuracy: {warmup_stats['warmup_accuracy']:.2%}")
        return conf_bar, warmup_traces, warmup_stats

    def reasoning_phase_with_reflection(self, messages: List[Dict], ground_truth: str, conf_bar: float, budget: int, trace_id_offset: int) -> Tuple[List[Dict], Dict]:
        """
        执行带反思的推理阶段 - 全面优化版
        - 批处理初始生成
        - 并发执行反思调用
        - 对修正后的路径进行质量控制，防止二次反思
        """
        print(f"[Reflection] Reasoning Phase with reflection (Optimized)")
        
        if budget <= 0:
            return [], {}
        
        t3 = time.time()
        
        # 1. 第一步：一次性批处理生成所有路径
        initial_choices = self._run_generation(messages, n=budget)
        if not initial_choices:
            return [], {}

        final_traces = [None] * budget
        traces_for_reflection = []

        for i, choice in enumerate(initial_choices):
            # 检查是否需要反思
            if (hasattr(choice, 'stop_reason') and 'gconf' in str(choice.stop_reason)) or \
               (hasattr(choice, 'finish_reason') and choice.finish_reason == 'stop' and
                hasattr(choice, 'stop_reason') and choice.stop_reason == "REFLECTIVE_STOP"):
                traces_for_reflection.append({"original_index": i, "choice": choice})
            else:
                # 如果路径正常完成，直接处理并保存
                trace_data = TraceProcessor.process_trace(
                    choice, trace_id_offset + i, ground_truth, self.config.CONFIDENCE_WINDOW_SIZE  # 修改这里
                )
                trace_data["used_reflection"] = False
                final_traces[i] = trace_data

        reflection_count = len(traces_for_reflection)
        print(f"[Reflection] Initial pass generated {len(initial_choices)} traces. {reflection_count} require reflection.")

        # 2. 第二步：并发处理所有需要反思的路径
        if traces_for_reflection:
            
            def run_single_reflection(trace_info):
                original_index = trace_info['original_index']
                original_choice = trace_info['choice']
                partial_path = original_choice.message.content
                
                reflection_prompt = create_reflection_prompt(messages[-1]['content'], partial_path)
                correction_messages = messages[:-1] + [{"role": "user", "content": reflection_prompt}]
                
                # 执行反思，让其生成完整的后续内容
                correction_choices = self._run_generation(correction_messages, n=1)
                
                if correction_choices:
                    correction_text = correction_choices[0].message.content
                    final_text = partial_path + "\n--- REFLECTION ---\n" + correction_text
                    original_choice.message.content = final_text
                    
                    # 处理这条经过修正的、完整的路径
                    trace_data = TraceProcessor.process_trace(
                        original_choice, trace_id_offset + original_index, ground_truth, self.config.CONFIDENCE_WINDOW_SIZE  # 修改这里
                    )
                    trace_data["used_reflection"] = True
                    
                    # 质量控制：如果修正后置信度依然很低，则打上"低质量"标签
                    if trace_data['min_conf'] < conf_bar:
                        print(f"Trace {original_index} still has low confidence after reflection. Flagging as low quality.")
                        trace_data["low_quality_after_reflection"] = True
                    
                    final_traces[original_index] = trace_data
            
            # 使用线程池并发执行所有反思任务
            with ThreadPoolExecutor(max_workers=self.config.MAX_WORKERS) as executor:
                list(tqdm(executor.map(run_single_reflection, traces_for_reflection), total=len(traces_for_reflection), desc="Running Reflections"))

        t4 = time.time()
        
        # 过滤掉处理失败的路径
        reasoning_traces = [t for t in final_traces if t is not None]

        reasoning_stats = TraceProcessor.calculate_statistics(reasoning_traces, "reasoning")
        reasoning_stats["reasoning_time"] = t4 - t3
        reasoning_stats["reflection_count"] = reflection_count
        
        print(f"[Reflection] Generated {len(reasoning_traces)} valid traces, {reflection_count} reflections were triggered.")
        return reasoning_traces, reasoning_stats

    def voting_phase(self, warmup_traces: List[Dict], reasoning_traces: List[Dict],
                     conf_bar: float, ground_truth: str) -> Tuple[Any, Dict]:
        """执行投票阶段 - 增加质量控制逻辑"""
        answers = []
        weights = []
        total_tokens = 0
        
        # 处理热身轨迹 (逻辑不变)
        for trace in warmup_traces:
            total_tokens += trace['token_count']
            if trace['min_conf'] >= conf_bar:
                answer = trace['extracted_answer']
                if answer is not None:
                    answers.append(answer)
                    weights.append(1)
        
        # 处理推理轨迹 (增加剪枝逻辑)
        for trace in reasoning_traces:
            total_tokens += trace['token_count']
            
            # 新增：智能剪枝 - 如果路径在反思后依然是低质量，则不参与投票
            if trace.get("low_quality_after_reflection", False):
                continue

            answer = trace['extracted_answer']
            if answer is not None:
                # 反思模式下，给使用反思的轨迹更高权重 #不要
                weight = 1.5 if trace.get("used_reflection", False) else 1.0
                answers.append(answer)
                weights.append(weight)
        
        voted_answer = weighted_majority_vote(answers, weights)
        
        is_voted_correct = False
        if voted_answer is not None and ground_truth:
            try:
                is_voted_correct = math_equal(voted_answer, ground_truth)
            except:
                is_voted_correct = str(voted_answer) == str(ground_truth)
        
        voting_results = {
            "voting_answers": answers,
            "voting_weights": weights,
            "voted_answer": voted_answer,
            "is_voted_correct": is_voted_correct,
            "voting_traces_count": len(answers),
            "voting_total_tokens": total_tokens,
        }
        
        return voted_answer, voting_results

    def process_single_problem(self, prompt: str, ground_truth: str, conf_bar: Optional[float] = None) -> Dict[str, Any]:
        """
        反思推理完整流程
        - 支持传入一个已校准的conf_bar，若不传则执行独立的warmup
        """
        start_time = time.time()
        
        messages = prepare_messages(prompt, self.model_path)
        
        warmup_traces = []
        warmup_stats = {}
        trace_id_offset = 0  # 新增

        if conf_bar is None:
            # 如果没有提供全局conf_bar，则执行自己的warmup
            conf_bar, warmup_traces, warmup_stats = self.warmup_phase(messages, ground_truth)
            reasoning_budget = self.config.TOTAL_BUDGET - self.config.WARMUP_TRACES
            trace_id_offset = self.config.WARMUP_TRACES  # 设置偏移量
        else:
            # 如果提供了全局conf_bar，则跳过warmup，所有budget都用于推理 #---实际推理轨迹数应该对齐，不可以把warmup的budget用于推理
            print(f"[Reflection] Using global conf_bar: {conf_bar:.4f}. Skipping warmup.")
            reasoning_budget = self.config.TOTAL_BUDGET - self.config.WARMUP_TRACES
            # 此时 trace_id_offset 保持为 0

        # 将偏移量传入
        reasoning_traces, reasoning_stats = self.reasoning_phase_with_reflection(messages, ground_truth, conf_bar, reasoning_budget, trace_id_offset)
        voted_answer, voting_results = self.voting_phase(warmup_traces, reasoning_traces, conf_bar, ground_truth)
        
        end_time = time.time()
        
        all_traces = warmup_traces + reasoning_traces
        overall_stats = TraceProcessor.calculate_statistics(all_traces, "overall")
        
        combined_stats = {**warmup_stats, **reasoning_stats, **overall_stats}
        combined_stats["total_time"] = end_time - start_time
        combined_stats["conf_bar"] = conf_bar
        
        results = {
            "reasoner": "reflection",
            "question": prompt,
            "ground_truth": ground_truth,
            "conf_bar": conf_bar,
            "warmup_traces": warmup_traces,
            "final_traces": reasoning_traces,
            "voting": voting_results,
            "statistics": combined_stats,
            "execution_time": end_time - start_time,
            "total_tokens": combined_stats.get("overall_total_tokens", 0),
            "is_correct": voting_results["is_voted_correct"],
            "reflection_count": reasoning_stats.get("reflection_count", 0),
            "timestamp": datetime.now().isoformat(),
        }
        
        print(f"[Reflection] Result: {voted_answer} ({'✅' if voting_results['is_voted_correct'] else '❌'})")
        return results

# --- 在 "5. 推理器基类和实现" 模块之后, "6. 数据加载和评测模块" 之前 ---

def calibrate_confidence_bar(config: Config, reasoner: BaseReasoner, data: List[Dict]) -> float:
    """在评测开始前，使用一部分数据进行全局置信度阈值校准"""
    print("="*80)
    print(f"🔬 Calibrating confidence threshold using first {config.CALIBRATION_PROBLEMS} problems...")
    print("="*80)
    
    all_min_confs = []
    calibration_data = data[:config.CALIBRATION_PROBLEMS]

    for i, problem in enumerate(tqdm(calibration_data, desc="Calibration")):
        prompt = problem.get("question") or problem.get("problem", "")
        messages = prepare_messages(prompt, reasoner.model_path)
        
        # 每个校准问题生成少量trace
        responses = reasoner._run_generation(messages, n=max(2, config.WARMUP_TRACES // 4))
        if not responses:
            continue
            
        for choice in responses:
            confs = compute_confidence([t.top_logprobs for t in choice.logprobs.content]) if choice.logprobs.content else []
            sliding_window = compute_least_grouped(confs, group_size=config.CONFIDENCE_WINDOW_SIZE)
            min_conf = min(sliding_window) if sliding_window else 0
            all_min_confs.append(min_conf)

    if not all_min_confs:
        print("⚠️ Calibration failed to generate any confidence scores. Using absolute minimum.")
        return config.ABSOLUTE_MIN_CONF_BAR

    calibrated_conf_bar = float(np.percentile(all_min_confs, config.CONFIDENCE_PERCENTILE))
    calibrated_conf_bar = max(calibrated_conf_bar, config.ABSOLUTE_MIN_CONF_BAR)
    
    print(f"📈 Calibration complete. Global conf_bar set to: {calibrated_conf_bar:.4f}")
    return calibrated_conf_bar

# --- 6. 数据加载和评测模块 ---
def load_dataset(file_path: str) -> List[Dict]:
    """加载数据集文件"""
    if not os.path.exists(file_path):
        print(f"Error: Dataset file not found at {file_path}")
        return []
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data.append(json.loads(line.strip()))
    return data

def run_single_problem_test(config: Config, deepconf_reasoner: DeepConfReasoner, 
                           reflection_reasoner: ReflectionReasoner, recorder: ResultRecorder):
    """运行单问题测试模式"""
    print("="*80)
    print("🧪 SINGLE PROBLEM TEST MODE")
    print("="*80)
    
    # 加载数据集
    data = load_dataset(config.DATASET_FILE)
    if not data or config.QUESTION_ID >= len(data):
        print(f"Error: Invalid question ID {config.QUESTION_ID}")
        return
    
    problem = data[config.QUESTION_ID]
    prompt = problem.get('question', '')
    ground_truth = str(problem.get('answer', '')).strip()
    
    print(f"📝 Question ID: {config.QUESTION_ID}")
    print(f"📝 Question: {prompt[:200]}...")
    print(f"📝 Ground Truth: {ground_truth}")
    
    # 同时测试两种方法
    methods = [
        ("DeepConf", deepconf_reasoner),
        ("Reflection", reflection_reasoner)
    ]
    
    results = {}
    
    for method_name, reasoner in methods:
        print(f"\n{'='*20} {method_name.upper()} MODE {'='*20}")
        
        start_time = time.time()
        result = reasoner.process_single_problem(prompt, ground_truth)
        end_time = time.time()
        
        results[method_name.lower()] = result
        
        # 更新记录器
        recorder.update_summary(method_name.lower(), {
            "is_correct": result["is_correct"],
            "total_tokens": result["total_tokens"],
            "execution_time": result["execution_time"]
        })
        
        # 详细数据记录
        detailed_data = {
            f"{method_name.lower()}_result": result
        }
        recorder.add_detailed_result(config.QUESTION_ID, detailed_data)
        
        print(f"\n{'='*40}")
        print(f"📊 {method_name} SUMMARY")
        print(f"{'='*40}")
        print(f"⏱️  Execution time: {result['execution_time']:.2f}s")
        print(f"🎯 Voted answer: {result['voting']['voted_answer']}")
        print(f"✅ Result: {'CORRECT' if result['is_correct'] else 'INCORRECT'}")
        print(f"🔢 Total tokens: {result['total_tokens']:,}")
        
        if method_name.lower() == "reflection":
            print(f"🤔 Reflections used: {result.get('reflection_count', 0)}")
    
    # 显示对比结果
    print(f"\n{'='*40}")
    print("🔍 COMPARISON RESULTS")
    print(f"{'='*40}")
    
    if len(results) == 2:
        deepconf_result = results["deepconf"]
        reflection_result = results["reflection"]
        
        print(f"Accuracy: DeepConf {'✅' if deepconf_result['is_correct'] else '❌'} vs "
              f"Reflection {'✅' if reflection_result['is_correct'] else '❌'}")
        print(f"Tokens: DeepConf {deepconf_result['total_tokens']:,} vs "
              f"Reflection {reflection_result['total_tokens']:,}")
        print(f"Time: DeepConf {deepconf_result['execution_time']:.2f}s vs "
              f"Reflection {reflection_result['execution_time']:.2f}s")
        
        if reflection_result['total_tokens'] > 0:
            token_eff = deepconf_result['total_tokens'] / reflection_result['total_tokens']
            print(f"Token Efficiency: {token_eff:.2f}x (DeepConf/Reflection)")
        
        if reflection_result['execution_time'] > 0:
            time_eff = deepconf_result['execution_time'] / reflection_result['execution_time']
            print(f"Time Efficiency: {time_eff:.2f}x (DeepConf/Reflection)")
    
    # 显示实时统计
    recorder.print_realtime_stats()

def run_benchmark_test(config: Config, deepconf_reasoner: DeepConfReasoner, 
                      reflection_reasoner: ReflectionReasoner, recorder: ResultRecorder):
    """运行完整benchmark测试 - 支持并行处理"""
    print("="*80)
    print("🚀 BENCHMARK TEST MODE")
    print("="*80)
    
    # 加载数据集
    data = load_dataset(config.DATASET_FILE)
    if not data:
        print("Cannot run benchmark, no data loaded.")
        return
    
    print(f"📊 Dataset: {config.DATASET_FILE} ({len(data)} problems)")
    print(f"🏃‍♂️ Running both DeepConf and Reflection on each problem...")
    if config.ENABLE_PARALLEL:
        print(f"⚡ Parallel processing enabled with {config.MAX_WORKERS} workers")
    else:
        print("🔄 Sequential processing mode")
    
    total_start_time = time.time()
    
    if config.ENABLE_PARALLEL:
        _run_benchmark_parallel(config, data, deepconf_reasoner, reflection_reasoner, recorder)
    else:
        _run_benchmark_sequential(config, data, deepconf_reasoner, reflection_reasoner, recorder)
    
    total_end_time = time.time()
    total_benchmark_time = total_end_time - total_start_time
    
    # 最终统计
    print(f"\n{'='*80}")
    print("🏁 BENCHMARK COMPLETED")
    print(f"{'='*80}")
    print(f"⏱️  Total benchmark time: {total_benchmark_time:.2f}s")
    print(f"📁 Summary file: {recorder.summary_file}")
    print(f"📁 Detailed file: {recorder.detailed_file}")
    
    # 显示最终对比
    recorder.print_realtime_stats()

def _run_benchmark_sequential(config: Config, data: List[Dict], 
                             deepconf_reasoner: DeepConfReasoner,
                             reflection_reasoner: ReflectionReasoner, 
                             recorder: ResultRecorder):
    """顺序执行benchmark - 原始版本"""
    for i, problem in enumerate(data):
        prompt = problem.get("question") or problem.get("problem", "")
        ground_truth = str(problem.get("answer", "")).strip()
        
        if not prompt or not ground_truth:
            print(f"⚠️  Skipping problem {i+1}: missing question or answer")
            continue
        
        print(f"\n{'='*60}")
        print(f"📝 Problem {i+1}/{len(data)}")
        print(f"{'='*60}")
        print(f"Question: {prompt[:150]}...")
        print(f"Ground Truth: {ground_truth}")
        
        # 运行两种方法
        methods = [
            ("deepconf", deepconf_reasoner),
            ("reflection", reflection_reasoner)
        ]
        
        problem_results = {}
        
        for method_name, reasoner in methods:
            print(f"\n--- Running {method_name.upper()} ---")
            
            try:
                start_time = time.time()
                result = reasoner.process_single_problem(prompt, ground_truth)
                end_time = time.time()
                
                problem_results[method_name] = result
                
                # 更新宏观统计
                recorder.update_summary(method_name, {
                    "is_correct": result["is_correct"],
                    "total_tokens": result["total_tokens"],
                    "execution_time": result["execution_time"]
                })
                
                # 显示结果
                print(f"[{method_name.upper()}] Time: {result['execution_time']:.2f}s, "
                      f"Tokens: {result['total_tokens']:,}, "
                      f"Result: {'✅' if result['is_correct'] else '❌'} "
                      f"({result['voting']['voted_answer']})")
                
            except Exception as e:
                print(f"❌ Error in {method_name}: {e}")
                continue
        
        # 记录详细数据
        if problem_results:
            recorder.add_detailed_result(i, {
                "question": prompt,
                "ground_truth": ground_truth,
                **problem_results
            })
        
        # 每10个问题显示一次实时统计
        if (i + 1) % 10 == 0 or i == len(data) - 1:
            recorder.print_realtime_stats()

def _run_benchmark_parallel(config: Config, data: List[Dict],
                           deepconf_reasoner: DeepConfReasoner,
                           reflection_reasoner: ReflectionReasoner,
                           recorder: ResultRecorder):
    """并行执行benchmark - 增加全局校准逻辑"""
    
    # 新增：在并行任务开始前执行全局校准
    global_conf_bar = calibrate_confidence_bar(config, reflection_reasoner, data)

    def process_single_problem_wrapper(args):
        """包装单个问题处理，用于并行执行 - 支持传入conf_bar"""
        i, problem, method_name, reasoner, conf_bar_arg = args
        
        prompt = problem.get("question") or problem.get("problem", "")
        ground_truth = str(problem.get("answer", "")).strip()
        
        if not prompt or not ground_truth:
            return None
        
        try:
            # 区分调用方式
            if method_name == "reflection" and conf_bar_arg is not None:
                result = reasoner.process_single_problem(prompt, ground_truth, conf_bar=conf_bar_arg)
            else:
                result = reasoner.process_single_problem(prompt, ground_truth)

            return {
                "problem_id": i,
                "method_name": method_name,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "result": result,
                "success": True
            }
        except Exception as e:
            print(f"❌ Error in problem {i+1} with {method_name}: {e}")
            return {
                "problem_id": i,
                "method_name": method_name,
                "error": str(e),
                "success": False
            }
    
    # 准备所有任务
    tasks = []
    valid_problems = []
    
    for i, problem in enumerate(data):
        prompt = problem.get("question") or problem.get("problem", "")
        ground_truth = str(problem.get("answer", "")).strip()
        
        if prompt and ground_truth:
            valid_problems.append((i, problem))
            # 为每个问题创建两个任务（deepconf和reflection）
            tasks.append((i, problem, "deepconf", deepconf_reasoner, None)) # deepconf不使用conf_bar
            tasks.append((i, problem, "reflection", reflection_reasoner, global_conf_bar)) # reflection使用全局conf_bar
    
    print(f"🔄 Processing {len(valid_problems)} problems with {len(tasks)} total tasks...")
    
    # 使用ThreadPoolExecutor执行并行任务
    completed_problems = {}  # {problem_id: {method: result}}
    
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_task = {executor.submit(process_single_problem_wrapper, task): task
                         for task in tasks}
        
        # 使用tqdm显示进度
        with tqdm(total=len(tasks), desc="Processing tasks") as pbar:
            for future in as_completed(future_to_task):
                result = future.result()
                pbar.update(1)
                
                if result and result["success"]:
                    problem_id = result["problem_id"]
                    method_name = result["method_name"]
                    
                    # 组织结果
                    if problem_id not in completed_problems:
                        completed_problems[problem_id] = {
                            "prompt": result["prompt"],
                            "ground_truth": result["ground_truth"]
                        }
                    
                    completed_problems[problem_id][method_name] = result["result"]
                    
                    # 更新宏观统计
                    recorder.update_summary(method_name, {
                        "is_correct": result["result"]["is_correct"],
                        "total_tokens": result["result"]["total_tokens"],
                        "execution_time": result["result"]["execution_time"]
                    })
                    
                    # 简化的进度显示
                    pbar.set_postfix({
                        "Problem": f"{problem_id+1}/{len(valid_problems)}",
                        "Method": method_name,
                        "Result": "✅" if result["result"]["is_correct"] else "❌"
                    })
    
    # 处理完成后，按顺序记录详细结果和显示统计
    print(f"\n📊 Processing completed results...")
    
    for problem_id in sorted(completed_problems.keys()):
        problem_data = completed_problems[problem_id]
        
        # 记录详细数据
        recorder.add_detailed_result(problem_id, problem_data)
        
        # 显示结果
        print(f"\nProblem {problem_id+1}: {problem_data['prompt'][:100]}...")
        
        for method_name in ["deepconf", "reflection"]:
            if method_name in problem_data:
                result = problem_data[method_name]
                print(f"  [{method_name.upper()}] "
                      f"Time: {result['execution_time']:.2f}s, "
                      f"Tokens: {result['total_tokens']:,}, "
                      f"Result: {'✅' if result['is_correct'] else '❌'} "
                      f"({result['voting']['voted_answer']})")
        
        # 每10个问题显示一次实时统计
        if (problem_id + 1) % 10 == 0 or problem_id == len(valid_problems) - 1:
            recorder.print_realtime_stats()

# --- 7. 主函数 ---
def main():
    """主函数"""
    config = Config()
    
    print("="*80)
    print("🧠 PERFECT UNIFIED REASONING EVALUATION SYSTEM")
    print("="*80)
    print(f"🔧 DeepConf API: {config.DEEPCONF_API_BASE_URL}")
    print(f"🔧 Reflection API: {config.REFLECTION_API_BASE_URL}")
    print(f"📁 Output Directory: {config.OUTPUT_DIR}")
    print(f"⚡ Parallel Processing: {'ENABLED' if config.ENABLE_PARALLEL else 'DISABLED'}")
    if config.ENABLE_PARALLEL:
        print(f"🧵 Max Workers: {config.MAX_WORKERS}")
    
    # 初始化组件
    recorder = ResultRecorder(config)
    deepconf_reasoner = DeepConfReasoner(config)
    reflection_reasoner = ReflectionReasoner(config)
    
    try:
        if config.SINGLE_TEST_MODE:
            run_single_problem_test(config, deepconf_reasoner, reflection_reasoner, recorder)
        else:
            run_benchmark_test(config, deepconf_reasoner, reflection_reasoner, recorder)
    
    except KeyboardInterrupt:
        print("\n🛑 Benchmark interrupted by user")
        recorder.print_realtime_stats()
    
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        recorder.print_realtime_stats()
    
    print(f"\n🎉 Evaluation completed! Check results in: {config.OUTPUT_DIR}")

if __name__ == "__main__":
    main()
