from agent.schemas import ResearchTask


def build_queries(task: ResearchTask) -> list[str]:
    """TODO：生成 1～3 条去重查询，保留技术名称、版本和目标维度。"""
    raise NotImplementedError("待实现研究员查询策略")
