// Reads and verifies a cartridge pack: the check a host makes before it loads one (spec, "Integrity").
// No Gradle, no native code. Used by cartridge-host-jvm and by the materializer plugin (verifyCartridge).
plugins {
    alias(libs.plugins.kotlinJvm)
    alias(libs.plugins.vanniktech.mavenPublish)
}

group = "sk.ainet.cartridge"
version = providers.gradleProperty("VERSION_NAME").get()

dependencies {
    // In the API: a pack's manifest and descriptor are handed out as JsonObject.
    api(libs.kotlinx.serialization.json)
    implementation(libs.optimumcode.json.schema.validator)

    testImplementation(kotlin("test"))
}

// Java 21 bytecode on whatever JDK runs the build, as the plugin that depends on this.
kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(21)
}

tasks.test {
    useJUnitPlatform()
}
