from distrops.orchestrator.engine import PipelineOrchestrator
from distrops.utils.utils import (load_config_file,
                                  init_ray_cluster
                                  )
from distrops.utils.config_utils import assert_no_search_spaces


def run_single_train(config_path: str):
    config = load_config_file(config_path=config_path)   
    infra_config = config.get("infrastructure", {})

    assert_no_search_spaces(config)

    
    init_ray_cluster(infra_config)
    orchestrator = PipelineOrchestrator(config)
    final_metrics = orchestrator.run()
    
    print(f"Pipeline execution complete. Final metrics: {final_metrics}")
    return final_metrics
     
