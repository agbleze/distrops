
# Specify resources dynamically per task

Different tasks may require different resource needs and this is considered in the design of distrops.
Example a preprocessing tasks may not require GPU but CPU of amounts different from other tasks. This detail 
distinction of task resource is configurable for tasks.


## Another

The resources key in config file is used to specify the resource to provision for that task

### Resource example

{"resources": {"cpu": 1, "gpu": 0.0}}

