/* Muse Glimmer 1.5's chat template as Radiance serves it:
 * deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja, the release's chat_template.jinja
 * with its `sameas` tests rewritten for this Jinja engine (the release's own text does not
 * compile here). The expected text is what the release template renders under jinja2. */
#include "rad_test.h"
#include "text/chat.h"

#include "util/json.h"
#include <string>

using namespace rad;
using json = Json;

static std::string muse15_template() {
    return read_file(std::string(RAD_CHAT_FIXTURES) +
                     "/../../../deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja");
}

static const json& hello() {
    static const json m = json::array({ { { "role", "user" }, { "content", "Hello" } } });
    return m;
}

TEST(museglimmer15_template_compiles_and_maps_reasoning_effort_to_a_strength) {
    const std::string src = muse15_template();
    REQUIRE(!src.empty());
    ChatTemplate t;
    REQUIRE_EQ(t.load(src, "<|begin_of_text|>", "<|end_of_text|>"), RAD_OK);
    CHECK(t.caps().tools);
    CHECK(t.caps().tool_calls);

    ChatPrompt p;
    REQUIRE_EQ(t.apply(hello(), json::array(), ChatOptions{}, &p), RAD_OK);
    /* The template opens with bos_token, as 1.0's does. */
    const std::string head = "<|begin_of_text|><|start|>system<|message|>You are an open source "
                             "large language model trained by Meta Superintelligence Labs\n\n"
                             "Knowledge cutoff: 2026-02-28.\n\nCurrent date: ";
    CHECK_EQ(p.prompt.substr(0, head.size()), head);
    CHECK(has(p.prompt, "\n\nReasoning strength: 512.\n\n"));   /* no effort named: xhigh */
    CHECK(has(p.prompt, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));
    CHECK(p.prompt.ends_with("<|start|>user<|message|>Hello<|eot|><|start|>assistant"));

    const std::pair<const char*, const char*> efforts[] = {
        { "low", "8" }, { "medium", "32" }, { "high", "256" }, { "xhigh", "512" } };
    for (const auto& [effort, strength] : efforts) {
        ChatOptions opt;
        opt.template_kwargs["reasoning_effort"] = json(effort).dump();
        ChatPrompt e;
        REQUIRE_EQ(t.apply(hello(), json::array(), opt, &e), RAD_OK);
        CHECK(has(e.prompt, std::string("\n\nReasoning strength: ") + strength + ".\n\n"));
    }
}

/* An OpenAI-shaped history: the call's arguments a JSON string and the tool turn named only by
 * its tool_call_id. The template takes arguments as a mapping and resolves the tool's name from
 * the matching call, so this renders as the release does with a dict and a name. */
TEST(museglimmer15_template_renders_functions_and_replays_an_openai_shaped_call) {
    ChatTemplate t;
    REQUIRE_EQ(t.load(muse15_template(), "<|begin_of_text|>", "<|end_of_text|>"), RAD_OK);
    const json tools = json::parse(R"([{"type":"function","function":{
        "name":"get_weather","description":"Get the weather.",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
    const json history = json::parse(R"([
      {"role":"user","content":"Weather in Osaka?"},
      {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function",
        "function":{"name":"get_weather","arguments":"{\"city\":\"Osaka\"}"}}]},
      {"role":"tool","tool_call_id":"call_1","content":"Sunny, 12C"}
    ])");
    ChatPrompt p;
    REQUIRE_EQ(t.apply(history, tools, ChatOptions{}, &p), RAD_OK);
    CHECK(has(p.prompt, "// Function schemas\n{\"name\": \"get_weather\", \"description\": \"Get the "
                        "weather.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": "
                        "{\"type\": \"string\"}}, \"required\": [\"city\"], \"additionalProperties\": "
                        "false}}\n"));
    CHECK(p.prompt.ends_with(
        "<|start|>user<|message|>Weather in Osaka?<|eot|><|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Osaka</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls><|eot|><|start|>tool get_weather<|message|>"
        "<tool_output name=\"get_weather\">\nSunny, 12C\n</tool_output><|eot|><|start|>assistant"));
}

TEST(museglimmer15_template_refuses_an_unknown_reasoning_effort_by_name) {
    ChatTemplate t;
    REQUIRE_EQ(t.load(muse15_template(), "<|begin_of_text|>", "<|end_of_text|>"), RAD_OK);
    ChatOptions opt;
    opt.quiet = true;
    opt.template_kwargs["reasoning_effort"] = "\"maximum\"";
    ChatPrompt p;
    CHECK(t.apply(hello(), json::array(), opt, &p) != RAD_OK);
    CHECK(has(p.error, "Unsupported reasoning_effort: maximum"));
}

/* Thinking off (enable_thinking false: reasoning_effort none or minimal) states low's strength,
 * and without tools opens the answer channel, so the reply carries no reasoning. With tools the
 * channel stays the model's, as a call needs a tool channel. */
TEST(museglimmer15_template_opens_the_answer_channel_when_thinking_is_off) {
    ChatTemplate t;
    REQUIRE_EQ(t.load(muse15_template(), "<|begin_of_text|>", "<|end_of_text|>"), RAD_OK);
    ChatOptions off;
    off.enable_thinking = false;
    ChatPrompt p;
    REQUIRE_EQ(t.apply(hello(), json::array(), off, &p), RAD_OK);
    CHECK(has(p.prompt, "\n\nReasoning strength: 8.\n\n"));
    CHECK(p.prompt.ends_with("<|start|>user<|message|>Hello<|eot|><|start|>assistant to=user<|message|>"));
    CHECK_EQ(p.generation_prompt, std::string("<|start|>assistant to=user<|message|>"));

    const json tools = json::parse(R"([{"type":"function","function":{"name":"ping",
        "description":"Ping.","parameters":{"type":"object","properties":{}}}}])");
    ChatPrompt tp;
    REQUIRE_EQ(t.apply(hello(), tools, off, &tp), RAD_OK);
    CHECK(has(tp.prompt, "\n\nReasoning strength: 8.\n\n"));
    CHECK(tp.prompt.ends_with("<|start|>user<|message|>Hello<|eot|><|start|>assistant"));

    /* On, as the release renders it. */
    ChatPrompt on;
    REQUIRE_EQ(t.apply(hello(), json::array(), ChatOptions{}, &on), RAD_OK);
    CHECK(on.prompt.ends_with("<|eot|><|start|>assistant"));
    CHECK(has(on.prompt, "\n\nReasoning strength: 512.\n\n"));
}
