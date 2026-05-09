try:
    from langchain_community.vectorstores.utils import DistanceStrategy
    print(f"DistanceStrategy.COSINE: {DistanceStrategy.COSINE}")
except ImportError:
    print("DistanceStrategy not found in langchain_community.vectorstores.utils")
    try:
        from langchain_core.vectorstores import DistanceStrategy
        print(f"DistanceStrategy.COSINE (core): {DistanceStrategy.COSINE}")
    except ImportError:
        print("DistanceStrategy not found in langchain_core.vectorstores")
