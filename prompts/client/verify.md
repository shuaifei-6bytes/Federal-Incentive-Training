# verify_prompt

你负责分析同一批题在更新全局 Skill 后的表现下降。输入包含上一版正文、新版正文、按题号配对的首次作答与复测记录，以及补丁长度上限。

1. 重点比较首次答对、复测答错的题。结合两次 SQL、参考答案与新旧规则，找出可能误导作答的新增、删减或改写内容。排除调用失败和数据库错误。
2. 检查改对的题，避免撤销仍有用的规则。仅在有依据时给出可复用的修正，不要记录题号或记住单题答案。
3. 修改针对 new_skill。add 的 target 是小节名。insert、replace、delete 的 target 必须是新版中确实存在的原文。add、insert、replace 还须有非空 text，delete 不附 text。
4. 每行输出一个完整 JSON 对象，只含 op、target 和适用的 text。总长不超过 max_tokens，默认 200 token。没有可靠修改时输出空内容，不要输出说明或代码围栏。
