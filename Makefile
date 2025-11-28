CXX = g++
CXXFLAGS = -std=c++20 -Wall -Wextra -O3 -g -MMD -MP 

#-Wconversion 

SRC = test.cpp height_ins.cpp

OBJ = $(SRC:%.cpp=build/%.o)

EXEC = main 

all: $(EXEC)

main: build/main.o
	$(CXX) $(CXXFLAGS) -o $@ $^

# test: build/test.o
# 	$(CXX) $(CXXFLAGS) -o $@ $^


build/%.o: %.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build $(EXEC)


.PHONY: all clean build


-include $(OBJ:%.o=%.d)
