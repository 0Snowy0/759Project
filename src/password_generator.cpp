#include "cpu_search.h"

#include <cstring>
#include <stdexcept>

CandidateIndex search_space_size(const SearchConfig& config) {
    if (config.password_length < MIN_PASSWORD_LENGTH ||
        config.password_length > MAX_PASSWORD_LENGTH) {
        throw std::invalid_argument("Password length must be 1-7");
    }
    const char* charset = nullptr;
    if (config.charset_size == sizeof(CHARSET_DIGITS) - 1) charset = CHARSET_DIGITS;
    else if (config.charset_size == sizeof(CHARSET_LOWERCASE) - 1) charset = CHARSET_LOWERCASE;
    else if (config.charset_size == sizeof(CHARSET_ALPHANUMERIC) - 1) charset = CHARSET_ALPHANUMERIC;
    if (!charset || std::memcmp(config.charset, charset, config.charset_size + 1) != 0) {
        throw std::invalid_argument("Use the digits, lowercase, or alphanumeric charset");
    }

    CandidateIndex total = 1;
    for (int i = 0; i < config.password_length; ++i) {
        total *= config.charset_size;
    }
    return total;
}

void validate_search_config(const SearchConfig& config) {
    const CandidateIndex total = search_space_size(config);
    if (config.start_index > total ||
        config.candidate_count > total - config.start_index) {
        throw std::invalid_argument("Candidate range is outside the search space");
    }
}

void index_to_password(CandidateIndex index, const SearchConfig& config,
                       char* password) {
    // Config and index must be valid, as required by common.h.
    for (int position = config.password_length - 1; position >= 0; --position) {
        password[position] = config.charset[index % config.charset_size];
        index /= config.charset_size;
    }
    password[config.password_length] = '\0';
}
