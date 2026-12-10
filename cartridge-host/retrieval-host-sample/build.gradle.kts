// A host on the JVM for a retrieval pack (retrieval-turbovec-rust, retrieval-turbovec-skainet): verify, load, ask.
// The same question and the same output as blueprints/retrieval-turbovec-rust/tools/host_example.c. Not published.
//
//   ./gradlew -p cartridge-host :retrieval-host-sample:run --args="<pack_dir> <keyid>=<public key .pem>"
plugins {
    alias(libs.plugins.kotlinJvm)
    application
}

dependencies {
    implementation(project(":cartridge-host-jvm"))
}

kotlin {
    jvmToolchain(25)
}

application {
    mainClass.set("RetrievalHostKt")
    // Calling native code is a restricted operation; a host says so when it starts the JVM.
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}
