// Local TCP server (127.0.0.1 only). Deliberately free of Geode / GD headers so the
// Winsock headers never clash with them.
#pragma once

#include <cstdint>
#include <vector>

namespace gdai::bridge {

// Starts the listener thread (idempotent). Returns false if the port is unavailable.
bool start(uint16_t port);
void stop();

bool connected();

// Blocking send of a complete frame. Drops the connection and returns false on error.
bool send(const std::vector<uint8_t>& frame);

// Blocking receive of one complete frame. Drops the connection and returns false on
// error / timeout / protocol mismatch.
bool recvFrame(uint8_t& type, std::vector<uint8_t>& payload, int timeoutMs);

}  // namespace gdai::bridge
