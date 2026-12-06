# VerdantFlare PhotoCraft App

独立专业创作类后处理应用（与 `blender` 平级，与 `image-mcp-server` 物理隔离），基于纯 Rust 开源引擎 **PhotoCraft (`v0.24.1`)** 与全商用清白纯 CPU 辅助算子，经 `verdantflare-studio` `/mcp` 统一暴露 `photocraft.*` 8 项公开工具。

## 1. 公开工具清单（2 同步 + 6 异步）

- 同步只读：`photocraft.document.inspect`、`photocraft.operation.get`
- 异步处理（必填 `idempotency_key`，单实例并发=1 排队）：`photocraft.portrait_retouch`、`photocraft.color_grade`、`photocraft.apply_sfx_makeup`、`photocraft.add_atmosphere`、`photocraft.composite_patch`、`photocraft.export_review`
- 原生 `command_batch` 仅留作内部 Engine Adapter，不对外暴露。

## 2. 本地测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
