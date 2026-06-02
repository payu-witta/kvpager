#pragma once

#include <memory>

#include "kvpager/kvpager.h"

namespace kvpager {

std::unique_ptr<Manager> make_paged_manager(const Config& cfg, Arena& arena);
std::unique_ptr<Manager> make_contig_manager(const Config& cfg, Arena& arena);

}
