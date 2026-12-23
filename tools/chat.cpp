// chat: a conversation with the model in the terminal.
//
//   build/release/bin/chat model.gguf [--system "You are ..."] [--no-think]
//
// A line is a message, and one that ends with \ goes on in the next line. Ctrl-C stops an answer,
// and what is there of it stays in the conversation. /help lists the commands. Input can also come
// from a pipe, one message per line.

#include "chat.h"
#include "chat_format.h"
#include "config.h"
#include "engine.h"
#include "gguf.h"
#include "tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <clocale>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <editline/readline.h>
#include <exception>
#include <iostream>
#include <optional>
#include <poll.h>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>

namespace {

using namespace qwen4;

constexpr const char *kUsage = "usage: chat model.gguf [--system \"text\"] [--no-think]\n";
constexpr const char *kHelp = "/new    start over\n"
                              "/think  turn thinking on or off\n"
                              "/quit   leave, as Ctrl-D does\n"
                              "Ctrl-C  stop the answer\n"
                              "A line that ends with \\ goes on in the next one.\n";

struct Options {
    std::string model;
    std::string system;
    bool thinking = true;
};

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--no-think") {
            o.thinking = false;
        } else if (a == "--system" && i + 1 < args.size()) {
            o.system = args[++i];
        } else if (!a.starts_with('-') && o.model.empty()) {
            o.model = a;
        } else {
            return std::nullopt;
        }
    }
    return o.model.empty() ? std::nullopt : std::optional(o);
}

// Set by Ctrl-C.
std::atomic<bool> interrupted = false;
static_assert(std::atomic<bool>::is_always_lock_free);

void on_interrupt(int /*signal*/) { interrupted = true; }

// From here on Ctrl-C only sets interrupted.
// note(johnkimec): without SA_RESTART, so that a wait for input ends too.
void catch_interrupt() {
    struct sigaction action = {};
    action.sa_handler = on_interrupt;
    sigaction(SIGINT, &action, nullptr);
}

// Reads lines, with editing and history in a terminal.
// note(johnkimec): libedit, which macOS brings along. a plain read of a terminal line stops at 1024
// bytes on macOS, about 340 Korean characters.
class Lines {
  public:
    explicit Lines(bool terminal) : terminal_(terminal) {}

    // Nothing at the end of the input. Ctrl-C empties the line.
    std::optional<std::string> next(const char *prompt) {
        if (!terminal_) {
            std::string line;
            return std::getline(std::cin, line) ? std::optional(line) : std::nullopt;
        }
        done_ = false;
        line_.reset();
        interrupted = false;
        rl_callback_handler_install(prompt, take);
        while (!done_) {
            pollfd in{.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
            if (poll(&in, 1, -1) > 0) {
                rl_callback_read_char();
            } else if (errno != EINTR) {
                break;
            } else if (interrupted.exchange(false)) {
                rl_callback_handler_remove();
                std::puts("");
                rl_callback_handler_install(prompt, take);
            }
        }
        if (line_ && !line_->empty()) {
            add_history(line_->c_str());
        }
        return std::exchange(line_, std::nullopt);
    }

  private:
    // libedit calls it with each finished line, or with nullptr at the end of the input.
    static void take(char *line) {
        rl_callback_handler_remove();
        done_ = true;
        if (line != nullptr) {
            line_ = line;
            std::free(line); // NOLINT(cppcoreguidelines-no-malloc), libedit allocated it
        }
    }

    static inline bool done_ = false;
    static inline std::optional<std::string> line_;
    bool terminal_;
};

// One message, which may take several lines.
std::optional<std::string> next_message(Lines &lines) {
    std::optional<std::string> message = lines.next("> ");
    while (message && message->ends_with('\\')) {
        message->back() = '\n';
        const std::optional<std::string> more = lines.next("  ");
        if (!more) {
            break;
        }
        *message += *more;
    }
    return message;
}

// Prints an answer as it comes, the thinking dimmed in a terminal.
class Printer {
  public:
    explicit Printer(bool terminal) : terminal_(terminal) {}

    void print(std::string_view text, bool thinking) {
        if (thinking != thinking_) {
            style(thinking ? "\033[2m" : "\033[0m");
            if (thinking_ && any_) {
                write("\n\n");
            }
            thinking_ = thinking;
            any_ = false;
        }
        if (!any_) { // no empty lines before the first words
            const std::size_t start = text.find_first_not_of(" \n");
            text.remove_prefix(std::min(start, text.size()));
            any_ = !text.empty();
        }
        write(text);
        std::fflush(stdout);
    }

    void end() {
        style("\033[0m");
        write("\n");
        std::fflush(stdout);
    }

  private:
    void style(std::string_view code) const {
        if (terminal_) {
            write(code);
        }
    }
    static void write(std::string_view s) { std::fwrite(s.data(), 1, s.size(), stdout); }

    bool terminal_;
    bool thinking_ = false;
    bool any_ = false; // of the thinking or of the answer
};

void answer(Chat &chat, std::string message, bool terminal) {
    const std::size_t needed = chat.prompt(message).size();
    if (needed >= kMaxTokens) {
        std::printf("[Not sent. With this message the conversation has %zu tokens, and the limit "
                    "is %zu with the answer. Shorten it, or start over with /new]\n",
                    needed, kMaxTokens);
        return;
    }
    Printer printer(terminal);
    const Reply reply = chat.say(
        std::move(message),
        [&](std::string_view text, bool thinking) { printer.print(text, thinking); },
        [] { return interrupted.load(); });
    printer.end();

    const std::size_t n = reply.generated.tokens.size();
    std::printf("[%zu of %zu tokens used", reply.prompt_tokens + n, kMaxTokens);
    if (n > 1) {
        std::printf(", %.1f tok/s", static_cast<double>(n - 1) * 1e3 / reply.generated.decode_ms);
    }
    if (reply.generated.stop == Stop::Cancelled) {
        std::printf(n > 0 ? ". Stopped" : ". Stopped before the answer, the message is dropped");
    } else if (reply.generated.stop == Stop::Limit) {
        std::printf(". The conversation is full and the answer is cut off. Start over with /new");
    }
    std::printf("]\n");
}

bool is_command(std::string_view line) {
    return line.size() > 1 && line[0] == '/' &&
           std::all_of(line.begin() + 1, line.end(),
                       [](char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; });
}

// Until /quit or the end of the input.
void loop(Chat &chat, bool terminal) {
    Lines lines(terminal);
    while (true) {
        std::fflush(stdout);
        std::optional<std::string> message = next_message(lines);
        if (!message) {
            return;
        }
        const std::string command = message->substr(0, message->find_last_not_of(" \t") + 1);
        if (command == "/quit") {
            return;
        }
        if (command == "/new") {
            chat.clear();
            std::printf("[New conversation]\n");
        } else if (command == "/think") {
            chat.set_thinking(!chat.thinking());
            std::printf("[Thinking is %s]\n", chat.thinking() ? "on" : "off");
        } else if (is_command(command)) {
            std::printf("%s", kHelp);
        } else if (message->find_first_not_of(" \t\r\n") != std::string::npos) {
            answer(chat, std::move(*message), terminal);
        }
    }
}

int run(std::span<char *const> args) {
    const std::optional<Options> opts = parse_options(args);
    if (!opts) {
        std::fprintf(stderr, "%s", kUsage);
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    const gguf::Model f = gguf::Model::open(opts->model);
    const Tokenizer tokenizer(f.meta());
    const ChatFormat format(f.meta(), tokenizer);
    Engine engine(f, read_config(f.meta()), {});
    const std::chrono::duration<double> load_s = std::chrono::steady_clock::now() - start;

    // note(johnkimec): libedit reads UTF-8 only if the locale says so.
    std::setlocale(LC_CTYPE, "UTF-8");
    catch_interrupt();
    Chat chat(engine, tokenizer, format, opts->system, opts->thinking);
    std::printf("Loaded in %.1f s. Thinking is %s. /help lists the commands.\n", load_s.count(),
                chat.thinking() ? "on" : "off");
    loop(chat, isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        return run({argv, static_cast<std::size_t>(argc)});
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
