# ADR-0001：开放编辑空间必须与评分工具同时更换

- 日期：2026-08-13
- 状态：proposed
- 相关：`docs/benchmark-design.md` §1 §4.4

## 背景

想做比 MLS-Bench 更 open-ended 的任务，直觉是放开它的 editable scope 限制。

## 已知证据（反对天真做法）

MLS-Bench `sections/4_experiments.tex:65` 明确 ablate 过：broader edit space **不提升**效果，
agent 会 "misuse this flexibility for off-target code modifications"，引入实现噪声反而降分。

## 决定

**不单独放开编辑面。** 放开编辑面必须同时满足两条：

1. 约束从「区域白名单」换成「不变量契约」（I/O 契约 + 计算预算 + harness 不可碰）；
2. 评分从「单一可执行指标」换成「Δ性能 / Δ理解 双轴 + 假设预注册」。

## 理由

MLS 的负结果是**在他们自己的单标量指标下**测得的。放开编辑面后 agent 可能做的事
（换范式、重构、发现原设定缺陷）在那个指标里无法被 credit，只能被计为噪声。
所以该消融证明的是"固定指标下放开编辑面有害"，而非"开放式科研不可评"。
噪声来自缺约束，不来自自由。

## 后果

- 工程量显著上升（沙箱 + 契约测试 + judge），故先复用 MLS 现成 scaffold（design §6 M0–M2）再动编辑面（M3）。
- **M3 是可证伪的 go/no-go**：若换了评分后仍复现"broader edit space 更差"，则 MLS 的收紧是对的，
  我们应转向 ResearchClawBench 那侧做过程评分。
