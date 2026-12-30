///|
/// Errors caused by invalid configuration, missing weights, shape mismatch, unsupported architecture, backend failure, tokenization, grammar or request validation.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  InvalidConfig(String)
  MissingWeight(String)
  ShapeMismatch(String)
  UnsupportedArch(String)
  BackendFailed(String)
  TokenError(String)
  GrammarRejected(String)
  InvalidRequest(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    InvalidConfig(msg) => logger.write_string("InvalidConfig(\{msg})")
    MissingWeight(msg) => logger.write_string("MissingWeight(\{msg})")
    ShapeMismatch(msg) => logger.write_string("ShapeMismatch(\{msg})")
    UnsupportedArch(msg) => logger.write_string("UnsupportedArch(\{msg})")
    BackendFailed(msg) => logger.write_string("BackendFailed(\{msg})")
    TokenError(msg) => logger.write_string("TokenError(\{msg})")
    GrammarRejected(msg) => logger.write_string("GrammarRejected(\{msg})")
    InvalidRequest(msg) => logger.write_string("InvalidRequest(\{msg})")
  }
}

///|
pub impl @moonward.ErrorClassified for Refused with fn error_class(self) {
  match self {
    BackendFailed(_) => @moonward.Broken
    _ => @moonward.Refused
  }
}

///|
/// Capacity limits exceeded: context length, paged KV capacity or batch token budget.
#derive(Eq, @debug.Debug)
pub(all) suberror Exceeded {
  ContextLength(limit~ : Int32, got~ : Int32)
  KvCapacity(limit~ : Int32, got~ : Int32)
  BatchBudget(limit~ : Int32, got~ : Int32)
}

///|
pub impl Show for Exceeded with fn output(self, logger) {
  match self {
    ContextLength(limit~, got~) =>
      logger.write_string("ContextLength(limit=\{limit}, got=\{got})")
    KvCapacity(limit~, got~) =>
      logger.write_string("KvCapacity(limit=\{limit}, got=\{got})")
    BatchBudget(limit~, got~) =>
      logger.write_string("BatchBudget(limit=\{limit}, got=\{got})")
  }
}

///|
pub impl @moonward.ErrorClassified for Exceeded with fn error_class(_self) {
  @moonward.Exceeded
}

///|
/// Internal runtime or storage corruption faults classified as `Broken`.
#derive(Eq, @debug.Debug)
pub(all) suberror Broken {
  StorageCorrupt(String)
  KernelFault(String)
}

///|
pub impl Show for Broken with fn output(self, logger) {
  match self {
    StorageCorrupt(msg) => logger.write_string("StorageCorrupt(\{msg})")
    KernelFault(msg) => logger.write_string("KernelFault(\{msg})")
  }
}

///|
pub impl @moonward.ErrorClassified for Broken with fn error_class(_self) {
  @moonward.Broken
}
