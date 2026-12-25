# compress_prompt

请把本轮训练补丁和上一轮验证补丁压缩成一份可上传的编辑建议。两者都针对 current_skill。
在 max_tokens 限制内优先保留能纠正错误、有明确适用条件且可复用的建议。合并同义项，缩短 text，保持 target 引用的原文不变。不要编造补丁之外的操作或夹带题目答案。

每行只输出一个完整 JSON 对象。op 取 add、insert、replace、delete。add 的 target 为小节名，其余操作的 target 为当前正文中的原文。除 delete 外均须提供 text。默认总长不超过 300 token，最后一行必须完整。不要加标题、解释或代码围栏。
