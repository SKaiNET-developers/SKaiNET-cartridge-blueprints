package sk.ainet.cartridge.host

/** `ctg_status` of the Runtime ABI. [UNKNOWN] stands for a code this host does not know. */
enum class Status(val code: Int) {
    OK(0),
    INVALID_ARG(-1),
    UNSUPPORTED(-2),
    PREFLIGHT(-3),
    LOAD(-4),
    BACKEND(-5),
    CANCELLED(-6),
    STATE(-7),
    ABI_MISMATCH(-8),
    INTERNAL(-99),
    UNKNOWN(Int.MIN_VALUE),
    ;

    companion object {
        fun of(code: Int): Status = entries.firstOrNull { it.code == code } ?: UNKNOWN
    }
}

/**
 * A call into the runtime returned a status other than `CTG_OK`, or the runtime library is not one this host can use.
 * [message] carries the runtime's `ctg_last_error` text where it gave one: for a person to read, not to parse.
 */
class CartridgeException(val status: Status, val code: Int, message: String) : RuntimeException(message) {
    constructor(status: Status, message: String) : this(status, status.code, message)
}
