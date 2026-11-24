import sys
import types

if sys.platform == "win32":
    try:
        import resource
    except ImportError:
        # 伪造一个最小可用的 resource 模块
        fake_resource = types.ModuleType("resource")
        fake_resource.RUSAGE_SELF = 0
        fake_resource.RUSAGE_CHILDREN = -1
        fake_resource.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=0)
        sys.modules["resource"] = fake_resource