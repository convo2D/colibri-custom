.PHONY: all gemma4 glm deepseek-v4 portable test check cuda-test clean install uninstall

all gemma4 glm deepseek-v4 portable test check cuda-test clean install uninstall:
	$(MAKE) -C c $@