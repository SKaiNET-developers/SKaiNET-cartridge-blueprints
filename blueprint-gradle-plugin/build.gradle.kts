// The reference materializer for cartridge blueprints (spec: SKaiNET-cartridge, blueprints.adoc).
// Gradle plugin id: sk.ainet.cartridge.blueprint
plugins {
    `kotlin-dsl`
    // Keep in step with `kotlin` in gradle/libs.versions.toml — a plugins block cannot read the
    // catalog, so these two literals are the third place the version lives.
    kotlin("jvm") version "2.4.21"
    kotlin("plugin.serialization") version "2.4.21"
    `java-gradle-plugin`
    // Same literal as `vanniktech-mavenPublish` in gradle/libs.versions.toml.
    id("com.vanniktech.maven.publish") version "0.37.0"
}

// Release version and POM come from this build's own gradle.properties, as in every published
// module of the group. It is an included build, so it does not see the repository's gradle.properties:
// VERSION_NAME is kept equal in both files, and the release workflow refuses a tag that differs from either.
group = "sk.ainet.cartridge"
version = providers.gradleProperty("VERSION_NAME").get()

dependencies {
    // Schemas, canonical JSON, digests and the pack verifier, shared with the host library. `api`: blueprint build
    // scripts use CanonicalJson.
    api("sk.ainet.cartridge:cartridge-pack:$version")
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.optimumcode.json.schema.validator)   // input schemas a blueprint brings (Inputs.kt)
    // Dog food: sources are fetched with SKaiNET's own data-source module (hf://, https, file, sha256, cache).
    implementation(libs.skainet.data.source)
    implementation(libs.kotlinx.coroutines.core)
    // skainet-data-source exposes kotlinx.io.Source in its public API but declares kotlinx-io as `implementation`
    // (upstream: should be `api`), so a consumer has to add it to compile against openSource()/copyTo().
    implementation(libs.kotlinx.io.core)

    testImplementation(kotlin("test"))
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(21)
}

gradlePlugin {
    plugins {
        register("cartridgeBlueprint") {
            id = "sk.ainet.cartridge.blueprint"
            implementationClass = "sk.ainet.cartridge.blueprint.gradle.BlueprintPlugin"
            displayName = "SKaiNET cartridge blueprint materializer"
            description = "Materializes a cartridge blueprint against a profile into a signed pack_dir."
        }
    }
}

// Maven Central: sk.ainet.cartridge:blueprint-gradle-plugin plus the plugin marker
// sk.ainet.cartridge.blueprint:sk.ainet.cartridge.blueprint.gradle.plugin. java-gradle-plugin and
// vanniktech produce both; everything is configured in gradle.properties, no mavenPublishing {} block.

// Functional tests run real Gradle builds (TestKit) against a synthetic blueprint.
val functionalTest: SourceSet by sourceSets.creating
gradlePlugin.testSourceSets(functionalTest)
configurations[functionalTest.implementationConfigurationName].extendsFrom(configurations.implementation.get(), configurations.testImplementation.get())
dependencies {
    // The synthetic-blueprint fixture is shared with the unit tests.
    functionalTest.implementationConfigurationName(sourceSets.main.get().output)
    functionalTest.implementationConfigurationName(sourceSets.test.get().output)
}

val functionalTestTask = tasks.register<Test>("functionalTest") {
    description = "Runs the TestKit functional tests."
    group = "verification"
    testClassesDirs = functionalTest.output.classesDirs
    classpath = functionalTest.runtimeClasspath
    useJUnitPlatform()
}

tasks.test {
    useJUnitPlatform()
}

tasks.check {
    dependsOn(functionalTestTask)
}
